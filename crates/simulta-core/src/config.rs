// File: simulta/crates/simulta-core/src/config.rs
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

use serde::Deserialize;

use crate::pool::{BuildError, CoreFilter, IdleConfig, NumaPolicy, PlacementStrategy, ThreadPoolBuilder};

const MAX_CONFIG_BYTES: u64 = 64 * 1024;
const MIN_STACK: usize = 64 * 1024;
const MAX_STACK: usize = 1 << 30;
const MAX_PREFIX: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumaMode {
    Auto,
    #[default]
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdleProfile {
    #[default]
    Balanced,
    LowLatency,
    PowerSaving,
}

/// Declarative pool configuration, typically loaded from TOML.
///
/// ```toml
/// num_threads = 16
/// numa = "auto"
/// numa_nodes = [0]
/// placement = "compact"
/// pin_threads = true
/// physical_cores_only = true
/// thread_name_prefix = "compute"
/// idle_profile = "low_latency"
/// timing = true
/// ```
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolConfig {
    pub num_threads: Option<usize>,
    pub numa: Option<NumaMode>,
    pub numa_nodes: Option<Vec<usize>>,
    pub placement: Option<PlacementStrategy>,
    pub pin_threads: Option<bool>,
    pub physical_cores_only: Option<bool>,
    pub thread_name_prefix: Option<String>,
    pub stack_size: Option<usize>,
    pub idle_profile: Option<IdleProfile>,
    pub spin_rounds: Option<u32>,
    pub yield_rounds: Option<u32>,
    pub park: Option<bool>,
    pub park_timeout_ms: Option<u64>,
    pub timing: Option<bool>,
    pub starvation_interval: Option<u32>,
    pub max_spinning: Option<usize>,
    pub cores: Option<CoreFilter>,
    pub reserve_threads: Option<usize>,
    pub external_spin_us: Option<u64>,
}

impl PoolConfig {
    pub fn from_toml_str(input: &str) -> Result<Self, BuildError> {
        if input.len() as u64 > MAX_CONFIG_BYTES {
            return Err(BuildError::InvalidConfig("configuration exceeds 64 KiB".into()));
        }
        let config: PoolConfig =
            toml::from_str(input).map_err(|e| BuildError::InvalidConfig(e.message().to_owned()))?;
        config.validate()?;
        Ok(config)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, BuildError> {
        let mut text = String::new();
        File::open(path.as_ref())
            .map_err(BuildError::Io)?
            .take(MAX_CONFIG_BYTES + 1)
            .read_to_string(&mut text)
            .map_err(BuildError::Io)?;
        Self::from_toml_str(&text)
    }

    pub fn validate(&self) -> Result<(), BuildError> {
        let invalid = |msg: &str| Err(BuildError::InvalidConfig(msg.to_owned()));
        if let Some(n) = self.num_threads
            && (n == 0 || n > 4096)
        {
            return invalid("num_threads must be within 1..=4096");
        }
        if let Some(nodes) = &self.numa_nodes {
            if nodes.is_empty() || nodes.len() > 1024 {
                return invalid("numa_nodes must list between 1 and 1024 node ids");
            }
            if self.numa == Some(NumaMode::Disabled) {
                return invalid("numa_nodes cannot be combined with numa = \"disabled\"");
            }
        }
        if let Some(size) = self.stack_size
            && !(MIN_STACK..=MAX_STACK).contains(&size)
        {
            return invalid("stack_size must be within 64 KiB..=1 GiB");
        }
        if let Some(prefix) = &self.thread_name_prefix {
            let valid = !prefix.is_empty()
                && prefix.len() <= MAX_PREFIX
                && prefix.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if !valid {
                return invalid("thread_name_prefix must be 1..=12 chars of [A-Za-z0-9_-]");
            }
        }
        if let Some(ms) = self.park_timeout_ms
            && (ms == 0 || ms > 60_000)
        {
            return invalid("park_timeout_ms must be within 1..=60000");
        }
        if self.external_spin_us.is_some_and(|us| us > 10_000) {
            return invalid("external_spin_us must not exceed 10000");
        }
        if self.reserve_threads.is_some_and(|n| n > 4096) {
            return invalid("reserve_threads must not exceed 4096");
        }
        if self.max_spinning.is_some_and(|n| n > 4096) {
            return invalid("max_spinning must not exceed 4096");
        }
        if self.starvation_interval == Some(0) {
            return invalid("starvation_interval must be at least 1");
        }
        if self.spin_rounds.is_some_and(|r| r > 1_000_000) || self.yield_rounds.is_some_and(|r| r > 1_000_000) {
            return invalid("spin_rounds and yield_rounds must not exceed 1000000");
        }
        Ok(())
    }

    pub(crate) fn apply(&self, mut builder: ThreadPoolBuilder) -> Result<ThreadPoolBuilder, BuildError> {
        self.validate()?;
        if let Some(n) = self.num_threads {
            builder = builder.num_threads(n);
        }
        builder = builder.numa(match (&self.numa_nodes, self.numa.unwrap_or_default()) {
            (Some(nodes), _) => NumaPolicy::Nodes(nodes.clone()),
            (None, NumaMode::Disabled) => NumaPolicy::Disabled,
            (None, NumaMode::Auto) => NumaPolicy::Auto,
        });
        if let Some(p) = self.placement {
            builder = builder.placement(p);
        }
        if let Some(pin) = self.pin_threads {
            builder = builder.pin_threads(pin);
        }
        if let Some(physical) = self.physical_cores_only {
            builder = builder.physical_cores_only(physical);
        }
        if let Some(prefix) = &self.thread_name_prefix {
            builder = builder.set_thread_prefix(prefix.clone());
        }
        if let Some(size) = self.stack_size {
            builder = builder.stack_size(size);
        }

        let mut idle = match self.idle_profile.unwrap_or_default() {
            IdleProfile::Balanced => IdleConfig::balanced(),
            IdleProfile::LowLatency => IdleConfig::low_latency(),
            IdleProfile::PowerSaving => IdleConfig::power_saving(),
        };
        if let Some(v) = self.spin_rounds {
            idle.spin_rounds = v;
        }
        if let Some(v) = self.yield_rounds {
            idle.yield_rounds = v;
        }
        if let Some(v) = self.park {
            idle.park = v;
        }
        if let Some(ms) = self.park_timeout_ms {
            idle.park_timeout = Duration::from_millis(ms);
        }
        builder = builder.idle(idle);

        if let Some(t) = self.timing {
            builder = builder.timing(t);
        }
        if let Some(n) = self.starvation_interval {
            builder = builder.starvation_interval(n);
        }
        if let Some(n) = self.max_spinning {
            builder = builder.max_spinning(n);
        }
        if let Some(us) = self.external_spin_us {
            builder = builder.external_spin(Duration::from_micros(us));
        }
        if let Some(n) = self.reserve_threads {
            builder = builder.reserve_threads(n);
        }
        if let Some(filter) = self.cores {
            builder = builder.cores(filter);
        }
        Ok(builder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_config() {
        let cfg = PoolConfig::from_toml_str(
            "num_threads = 2\nplacement = \"spread\"\nidle_profile = \"low_latency\"\nthread_name_prefix = \"calc\"\n",
        )
        .expect("valid config");
        assert_eq!(cfg.num_threads, Some(2));
        assert_eq!(cfg.placement, Some(PlacementStrategy::Spread));
        let pool = ThreadPoolBuilder::from_config(&cfg).expect("builder").build().expect("pool");
        assert_eq!(pool.current_num_threads(), 2);
    }

    #[test]
    fn rejects_invalid_config() {
        assert!(PoolConfig::from_toml_str("num_threads = 0").is_err());
        assert!(PoolConfig::from_toml_str("thread_name_prefix = \"bad name;\"").is_err());
        assert!(PoolConfig::from_toml_str("unknown_key = 1").is_err());
        assert!(PoolConfig::from_toml_str("park_timeout_ms = 0").is_err());
    }
}
