//! Spring bones [design: NVForever's own addition, not a fact about the original game]:
//! chains of skeleton nodes (hair, cloth, soft body parts) that swing behind the animated
//! pose, as VRM 1.0's SpringBone does (the VRM Consortium's `VRMC_springBone-1.0`
//! specification, the algorithm of its reference loader three-vrm). A skeleton carries
//! its settings as JSON in a `NiStringExtraData` named [`EXTRA_DATA_NAME`] ([`config`]);
//! [`solver`] steps them; [`wind`] gives the weather's wind its gusts. No engine types:
//! the caller hands poses in and writes the rotations out.

pub mod config;
pub mod solver;
pub mod wind;

pub use config::{parse, Chain, Collider, Joint, Rig, Shape};
pub use solver::{Affine, Forces, Pose, Shove, Sim};
pub use wind::{Gusts, WIND_FORCE};

/// The name of the `NiStringExtraData` holding a skeleton's spring-bone settings.
pub const EXTRA_DATA_NAME: &str = "NVF:SpringBones";
