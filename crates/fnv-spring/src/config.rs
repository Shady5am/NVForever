//! The `NVF:SpringBones` settings, version 1 [design]: chains of node names with each
//! joint's stiffness, gravity, drag and hit radius, and groups of collider shapes on
//! nodes. Lengths are game units in the node's own space; gravity pulls along the game's
//! down (−Z). Joints follow VRM 1.0: in each chain every listed joint but the last is
//! simulated, the next listed joint is its tail, and the last is only a tip.

use serde::Deserialize;

/// A skeleton's spring-bone settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Rig {
    pub chains: Vec<Chain>,
    pub collider_groups: Vec<Vec<Collider>>,
    /// How strongly the weather's wind pushes (1: as designed).
    pub wind: f32,
    /// How strongly hits and blasts shove (1: as designed).
    pub impulse: f32,
}

/// One chain: its joints in order from the root, and the collider groups it keeps out of.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Chain {
    pub name: String,
    pub joints: Vec<Joint>,
    #[serde(default)]
    pub colliders: Vec<usize>,
}

/// One listed joint: a skeleton node and how it swings (VRM 1.0 SpringBone joint).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Joint {
    pub node: String,
    pub stiffness: f32,
    pub gravity: f32,
    pub drag: f32,
    /// Hit radius against colliders, game units.
    pub radius: f32,
}

/// A collider shape on a node, in the node's space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Sphere { offset: [f32; 3], radius: f32 },
    Capsule { offset: [f32; 3], tail: [f32; 3], radius: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Collider {
    pub node: String,
    pub shape: Shape,
}

#[derive(Deserialize)]
struct RawSphere {
    offset: [f32; 3],
    radius: f32,
}

#[derive(Deserialize)]
struct RawCapsule {
    offset: [f32; 3],
    tail: [f32; 3],
    radius: f32,
}

#[derive(Deserialize)]
struct RawCollider {
    node: String,
    sphere: Option<RawSphere>,
    capsule: Option<RawCapsule>,
}

#[derive(Deserialize)]
struct RawRig {
    version: u32,
    chains: Vec<Chain>,
    #[serde(default)]
    collider_groups: Vec<Vec<RawCollider>>,
    #[serde(default = "one")]
    wind: f32,
    #[serde(default = "one")]
    impulse: f32,
}

fn one() -> f32 {
    1.0
}

fn finite(what: &str, v: f32) -> Result<f32, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{what} is not a finite number"))
    }
}

/// Read and check `NVF:SpringBones` JSON. Errors name what is wrong; nothing half-read
/// is returned.
pub fn parse(json: &str) -> Result<Rig, String> {
    let raw: RawRig = serde_json::from_str(json).map_err(|e| format!("not spring-bone JSON: {e}"))?;
    if raw.version != 1 {
        return Err(format!("version {} is not 1", raw.version));
    }
    let mut groups = Vec::with_capacity(raw.collider_groups.len());
    for g in raw.collider_groups {
        let mut out = Vec::with_capacity(g.len());
        for c in g {
            let shape = match (c.sphere, c.capsule) {
                (Some(s), None) => Shape::Sphere { offset: s.offset, radius: s.radius },
                (None, Some(k)) => Shape::Capsule { offset: k.offset, tail: k.tail, radius: k.radius },
                _ => return Err(format!("collider on {} needs exactly one of sphere or capsule", c.node)),
            };
            let (nums, r): (Vec<f32>, f32) = match shape {
                Shape::Sphere { offset, radius } => (offset.to_vec(), radius),
                Shape::Capsule { offset, tail, radius } => (offset.iter().chain(&tail).copied().collect(), radius),
            };
            for v in nums.iter().chain([&r]) {
                finite(&format!("collider on {}", c.node), *v)?;
            }
            if r < 0.0 {
                return Err(format!("collider on {} has a negative radius", c.node));
            }
            out.push(Collider { node: c.node, shape });
        }
        groups.push(out);
    }
    for c in &raw.chains {
        if c.joints.len() < 2 {
            return Err(format!("chain {} needs at least 2 joints (the last is its tip)", c.name));
        }
        if let Some(&g) = c.colliders.iter().find(|&&g| g >= groups.len()) {
            return Err(format!("chain {} names collider group {g} of {}", c.name, groups.len()));
        }
        for j in &c.joints {
            for (what, v) in [("stiffness", j.stiffness), ("gravity", j.gravity), ("drag", j.drag), ("radius", j.radius)] {
                finite(&format!("{} {what}", j.node), v)?;
            }
            if j.stiffness < 0.0 || j.radius < 0.0 || j.gravity < 0.0 {
                return Err(format!("{}: stiffness, gravity and radius must not be negative", j.node));
            }
        }
    }
    Ok(Rig { chains: raw.chains, collider_groups: groups, wind: finite("wind", raw.wind)?, impulse: finite("impulse", raw.impulse)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = r#"{
        "version": 1,
        "chains": [
            {"name": "Hair_01", "colliders": [0], "joints": [
                {"node": "J1", "stiffness": 1.43, "gravity": 0.3, "drag": 0.15, "radius": 0.84},
                {"node": "J2", "stiffness": 1.43, "gravity": 0.3, "drag": 0.15, "radius": 0.84},
                {"node": "J3", "stiffness": 1.43, "gravity": 0.3, "drag": 0.15, "radius": 0.84}
            ]}
        ],
        "collider_groups": [[
            {"node": "Bip01 Head", "sphere": {"offset": [0, 0, 5], "radius": 5.96}},
            {"node": "Bip01 L Thigh", "capsule": {"offset": [0, 0, 0], "tail": [0, 0, -30], "radius": 4.9}}
        ]]
    }"#;

    #[test]
    fn parses_the_spec_example() {
        let rig = parse(EXAMPLE).unwrap();
        assert_eq!(rig.chains.len(), 1);
        let c = &rig.chains[0];
        assert_eq!((c.name.as_str(), c.joints.len(), c.colliders.as_slice()), ("Hair_01", 3, &[0usize][..]));
        assert_eq!(c.joints[1].node, "J2");
        assert!((c.joints[0].stiffness - 1.43).abs() < 1e-6 && (c.joints[0].radius - 0.84).abs() < 1e-6);
        assert_eq!(rig.collider_groups.len(), 1);
        assert_eq!(rig.collider_groups[0][0].node, "Bip01 Head");
        assert_eq!(rig.collider_groups[0][0].shape, Shape::Sphere { offset: [0.0, 0.0, 5.0], radius: 5.96 });
        assert_eq!(rig.collider_groups[0][1].shape, Shape::Capsule { offset: [0.0; 3], tail: [0.0, 0.0, -30.0], radius: 4.9 });
        assert_eq!((rig.wind, rig.impulse), (1.0, 1.0));
    }

    #[test]
    fn rejects_bad_input() {
        let bad = [
            EXAMPLE.replace("\"version\": 1", "\"version\": 2"),
            r#"{"version": 1, "chains": [{"name": "C", "joints": [{"node": "J1", "stiffness": 1, "gravity": 0, "drag": 0.4, "radius": 1}]}], "collider_groups": []}"#.to_string(),
            EXAMPLE.replace("\"colliders\": [0]", "\"colliders\": [5]"),
            EXAMPLE.replacen("\"radius\": 0.84", "\"radius\": -1", 1),
            EXAMPLE.replacen("\"drag\": 0.15", "\"drag\": 1e999", 1),
            EXAMPLE.replacen("\"stiffness\": 1.43", "\"stiffness\": -1", 1),
            "not json".to_string(),
        ];
        let why = ["version 2", "at least 2 joints", "collider group 5", "negative", "not spring-bone JSON", "negative", "not spring-bone JSON"];
        for (i, (b, w)) in bad.iter().zip(why).enumerate() {
            let e = parse(b).expect_err(&format!("case {i} was accepted:\n{b}"));
            assert!(e.contains(w), "case {i}: {e:?} does not say {w:?}");
        }
    }
}
