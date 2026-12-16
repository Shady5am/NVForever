//! Spring bones: hair, cloth and soft parts that move by simulation, not by baked
//! animation (Mia-NV docs/superpowers/specs/2026-12-15-mia-physics-design.md).
//!
//! A skeleton that carries `NVF:SpringBones` (NiStringExtraData on its root, JSON read
//! by `fnv_spring::parse`) gets a [`SpringSim`] on its rig. Each frame, after the
//! transforms are propagated, its chains are stepped (fixed 1/60 s steps, at most 4) in
//! game space against the frame's pose, and the joints' local rotations and world
//! transforms are written back, so the skin draws them this frame.
//!
//! Forces: gravity (per joint), the weather's wind ([`crate::tree::wind_vector`], none
//! indoors) with gusts ([`fnv_spring::Gusts`]), hits ([`ActorPush`]) and blasts
//! ([`ExplosionFx`], within the EXPL's radius).
//!
//! A chain starts at rest the first time its actor is drawn near, after a jump (more
//! than [`JUMP`] units in a frame: a teleport, a door), and when it comes back in range.
//! Skeletons without the extra data are not touched.

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;
use bevy::transform::TransformSystems;
use fnv_spring::{Affine, Forces, Gusts, Pose, Shove, Sim};
use nvf_play::combat::{ActorPush, Combat, ExplosionFx};

use crate::limbs::ActorRig;

/// Beyond this distance from the player a rig is not simulated [design].
pub const RANGE: f32 = 4096.0;
/// A root that moves more than this in a frame has jumped: its chains start at rest [design].
pub const JUMP: f32 = 140.0;
/// A hit's reach around its point [design: a metre].
pub const HIT_REACH: f32 = 70.0;
/// A blast whose EXPL radius is unknown reaches this far [ruling].
pub const BLAST_FALLBACK: f32 = 300.0;
/// A blast's change of velocity at its centre, game units per second [ruling].
pub const BLAST_DV: f32 = 600.0;

pub struct SpringBonesPlugin;

impl Plugin for SpringBonesPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, simulate.after(TransformSystems::Propagate));
    }
}

/// A rig's spring simulation.
#[derive(Component)]
pub struct SpringSim {
    sim: Sim,
    gusts: Gusts,
    /// The skeleton indices of every joint, in skeleton order (parents first).
    joints: Vec<usize>,
    clock: f32,
    last_root: Option<Vec3>,
}

/// A rig whose spring settings were refused (warned once).
#[derive(Component)]
pub struct NoSprings;

/// Bevy world -> game world: game (x, y, z) is Bevy (x, -z, y)... as a rotation,
/// game = R * bevy with R a quarter turn about X.
fn to_game_rot() -> Quat {
    Quat::from_rotation_x(FRAC_PI_2)
}

fn affine_of(rot: Quat, pos: Vec3, scale: f32) -> Affine {
    Affine { rot: rot.to_array(), pos: pos.to_array(), scale }
}

/// The frame's pose of one rig, game space.
struct FramePose<'a> {
    by_name: &'a HashMap<String, usize>,
    parents: &'a [Option<usize>],
    rest: &'a [Transform],
    worlds: &'a [Option<Affine>],
}

impl Pose for FramePose<'_> {
    fn world(&self, node: &str) -> Option<Affine> {
        *self.worlds.get(*self.by_name.get(node)?)?
    }
    fn parent_world(&self, node: &str) -> Option<Affine> {
        let p = (*self.parents.get(*self.by_name.get(node)?)?)?;
        *self.worlds.get(p)?
    }
    fn local(&self, node: &str) -> Option<Affine> {
        let t = self.rest.get(*self.by_name.get(node)?)?;
        Some(affine_of(t.rotation, t.translation, t.scale.x))
    }
}

fn seed_of(reference: u32) -> u64 {
    u64::from(reference).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5bd1_e995
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn simulate(
    mut commands: Commands,
    time: Res<Time>,
    sky: Option<Res<crate::sky::SkyState>>,
    combat: Option<Res<Combat>>,
    player: Option<Res<nvf_play::player::Player>>,
    mut pushes: MessageReader<ActorPush>,
    mut booms: MessageReader<ExplosionFx>,
    mut rigs: Query<(Entity, &ActorRig, Option<&mut SpringSim>), Without<NoSprings>>,
    seen: Query<&InheritedVisibility>,
    mut nodes: Query<(&mut Transform, &mut GlobalTransform)>,
) {
    let dt = time.delta_secs();
    let hits: Vec<ActorPush> = pushes.read().copied().collect();
    let blasts: Vec<([f32; 3], f32)> = booms
        .read()
        .map(|e| {
            let r = combat.as_deref().and_then(|c| c.forms.explosions.get(&e.explosion)).map_or(0.0, |x| x.radius);
            (e.point, if r > 0.0 { r } else { BLAST_FALLBACK })
        })
        .collect();
    let wind = sky.as_deref().map(crate::tree::wind_vector).unwrap_or(Vec4::ZERO);
    let wind_dir = Vec3::from(nvf_play::space::to_game(wind.truncate())).normalize_or_zero();
    let feet = player.as_deref().map(|p| Vec3::from(p.feet));
    let r = to_game_rot();

    for (entity, rig, sim) in &mut rigs {
        let Some(sim) = sim else {
            let Some(text) = rig.skel.spring_bones.as_deref() else {
                commands.entity(entity).insert(NoSprings);
                continue;
            };
            match fnv_spring::parse(text) {
                Ok(parsed) => {
                    let mut joints: Vec<usize> = parsed.chains.iter().flat_map(|c| c.joints.iter()).filter_map(|j| rig.skel.by_name.get(&j.node).copied()).collect();
                    joints.sort_unstable();
                    joints.dedup();
                    info!("spring bones: actor {:08X}: {} chains, {} joints ({})", rig.reference, parsed.chains.len(), joints.len(), rig.skeleton);
                    commands.entity(entity).insert(SpringSim { sim: Sim::new(parsed), gusts: Gusts::new(seed_of(rig.reference)), joints, clock: 0.0, last_root: None });
                }
                Err(e) => {
                    warn!("spring bones: actor {:08X}: {} refused: {e}", rig.reference, rig.skeleton);
                    commands.entity(entity).insert(NoSprings);
                }
            }
            continue;
        };
        let sim = sim.into_inner();
        let Some(&root_e) = rig.nodes.first() else { continue };
        let Ok((_, root_g)) = nodes.get(root_e) else { continue };
        let root = r * root_g.translation();
        let drawn = seen.get(root_e).map_or(true, |v| v.get());
        let near = feet.is_none_or(|f| f.distance(root) <= RANGE);
        if !drawn || !near {
            sim.last_root = None; // back in range: start at rest
            continue;
        }
        let jumped = sim.last_root.is_some_and(|p| p.distance(root) > JUMP);
        let first = sim.last_root.is_none();
        sim.last_root = Some(root);

        let worlds: Vec<Option<Affine>> = rig
            .nodes
            .iter()
            .map(|&e| {
                let (_, g) = nodes.get(e).ok()?;
                let (s, q, t) = g.to_scale_rotation_translation();
                Some(affine_of(r * q, r * t, s.x))
            })
            .collect();
        let pose = FramePose { by_name: &rig.skel.by_name, parents: &rig.skel.parents, rest: &rig.skel.locals, worlds: &worlds };
        if first || jumped {
            sim.sim.reset(&pose);
        }

        sim.clock += dt;
        let mut shoves: Vec<Shove> = hits.iter().filter(|h| h.form_id == rig.reference).map(|h| Shove { point: h.point, dv: h.dv, reach: HIT_REACH }).collect();
        for &(point, radius) in &blasts {
            let away = root - Vec3::from(point);
            let d = away.length();
            if d < radius {
                let dv = away.normalize_or_zero() * BLAST_DV * (1.0 - d / radius);
                shoves.push(Shove { point, dv: dv.to_array(), reach: radius });
            }
        }
        let forces = Forces { wind: sim.gusts.sample(sim.clock, wind_dir.to_array(), wind.w), shoves };
        let rots: HashMap<String, Quat> = sim.sim.step(dt, &pose, &forces).into_iter().map(|(n, q)| (n, Quat::from_array(q).normalize())).collect();
        if rots.is_empty() {
            continue;
        }
        // Write the local rotations, then the joints' world transforms, parents first.
        for &i in &sim.joints {
            let Some(name) = rig.skel.names.get(i).and_then(|n| n.as_deref()) else { continue };
            let parent_g = rig.skel.parents[i].and_then(|p| nodes.get(rig.nodes[p]).ok().map(|(_, g)| *g));
            let Ok((mut t, mut g)) = nodes.get_mut(rig.nodes[i]) else { continue };
            if let Some(q) = rots.get(name) {
                t.rotation = *q;
            }
            if let Some(pg) = parent_g {
                *g = pg.mul_transform(*t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_rotation_matches_space_to_game() {
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert!((to_game_rot() * v - Vec3::from(nvf_play::space::to_game(v))).length() < 1e-5);
    }
}
