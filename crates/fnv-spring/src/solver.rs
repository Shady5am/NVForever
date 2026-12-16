//! The VRM 1.0 SpringBone step (three-vrm `VRMSpringBoneJoint.update`) [design]. Each
//! simulated joint keeps its tail's world position now and one step ago; a step adds
//! the tail's inertia (damped by drag), a pull back toward the animated rest direction
//! (stiffness), gravity and wind, holds the tail at bone length, pushes it out of the
//! chain's colliders, and turns the joint to point at it. Stiffness, gravity and wind are
//! game units per second (VRM's metre values ×70). Steps are a fixed 1/60 s, at most 4 a
//! frame.

use crate::config::{Rig, Shape};

/// A rigid transform with uniform scale: rotation (quaternion x, y, z, w), position,
/// scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine {
    pub rot: [f32; 4],
    pub pos: [f32; 3],
    pub scale: f32,
}

impl Affine {
    fn point(&self, p: [f32; 3]) -> [f32; 3] {
        add(self.pos, rotate(self.rot, scale(p, self.scale)))
    }
    fn then(&self, local: &Affine) -> Affine {
        Affine { rot: qmul(self.rot, local.rot), pos: self.point(local.pos), scale: self.scale * local.scale }
    }
}

/// The skeleton as the frame's animation left it, by node name.
pub trait Pose {
    /// A node's world transform (the parents of chains and the collider nodes).
    fn world(&self, node: &str) -> Option<Affine>;
    /// The world transform of a chain's first joint's parent.
    fn parent_world(&self, node: &str) -> Option<Affine>;
    /// A chain joint's rest transform under its parent (what the animation gives it).
    fn local(&self, node: &str) -> Option<Affine>;
}

/// A push at a point: `dv` is the change of velocity, game units per second, full at
/// the point and nothing beyond `reach`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shove {
    pub point: [f32; 3],
    pub dv: [f32; 3],
    pub reach: f32,
}

/// What pushes the chains this frame. `wind` is game units per second, as gravity.
#[derive(Debug, Clone, PartialEq)]
pub struct Forces {
    pub wind: [f32; 3],
    pub shoves: Vec<Shove>,
}

/// The fixed step [design].
pub const STEP: f32 = 1.0 / 60.0;
/// At most this many steps a frame: a long frame is not caught up on [design].
pub const MAX_STEPS: u32 = 4;
const GRAVITY_DIR: [f32; 3] = [0.0, 0.0, -1.0];
/// Passes over a chain's colliders per step.
const COLLISION_PASSES: usize = 8;

#[derive(Debug, Clone)]
struct JointState {
    node: String,
    stiffness: f32,
    gravity: f32,
    drag: f32,
    radius: f32,
    /// The tail's position under this joint at rest, and its direction (unit).
    axis: [f32; 3],
    length: f32,
    tail: [f32; 3],
    prev: [f32; 3],
}

#[derive(Debug, Clone)]
struct ChainState {
    joints: Vec<JointState>,
    colliders: Vec<usize>,
}

/// One actor's spring bones.
#[derive(Debug, Clone)]
pub struct Sim {
    rig: Rig,
    chains: Vec<Option<ChainState>>,
    carry: f32,
    ready: bool,
}

impl Sim {
    pub fn new(rig: Rig) -> Sim {
        let n = rig.chains.len();
        Sim { rig, chains: vec![None; n], carry: 0.0, ready: false }
    }

    /// Put every chain at rest in `pose`.
    pub fn reset(&mut self, pose: &dyn Pose) {
        self.carry = 0.0;
        self.ready = true;
        for (i, c) in self.rig.chains.iter().enumerate() {
            self.chains[i] = rest_chain(c, pose);
        }
    }

    /// The tails' world positions, by joint (for tests and debugging views).
    pub fn tails(&self) -> Vec<(String, [f32; 3])> {
        self.chains.iter().flatten().flat_map(|c| c.joints.iter().map(|j| (j.node.clone(), j.tail))).collect()
    }

    /// Advance by `dt` seconds and return each simulated joint's local rotation.
    pub fn step(&mut self, dt: f32, pose: &dyn Pose, forces: &Forces) -> Vec<(String, [f32; 4])> {
        if !self.ready {
            self.reset(pose);
        }
        let steps = if dt.is_finite() && dt > 0.0 {
            self.carry += dt;
            let n = ((self.carry / STEP) as u32).min(MAX_STEPS);
            self.carry = (self.carry - n as f32 * STEP).clamp(0.0, STEP);
            n
        } else {
            0
        };
        let mut out = Vec::new();
        for ci in 0..self.chains.len() {
            let Some(mut chain) = self.chains[ci].take() else {
                // A chain whose nodes were missing at rest: try again next time.
                self.chains[ci] = rest_chain(&self.rig.chains[ci], pose);
                continue;
            };
            let mut rots = None;
            for k in 0..steps {
                let shoves = if k == 0 { forces.shoves.as_slice() } else { &[] };
                rots = step_chain(&mut chain, &self.rig, pose, forces.wind, shoves);
                if rots.is_none() {
                    break;
                }
            }
            let rots = match (steps, rots) {
                (0, _) => Some(current(&chain, pose)),
                (_, r) => r,
            };
            match rots.flatten() {
                Some(r) => {
                    out.extend(r);
                    self.chains[ci] = Some(chain);
                }
                None => {
                    // Bad numbers: back to rest, and the rest rotations drawn.
                    out.extend(chain.joints.iter().filter_map(|j| Some((j.node.clone(), finite_or_identity(pose.local(&j.node)?.rot)))));
                    self.chains[ci] = rest_chain(&self.rig.chains[ci], pose);
                }
            }
        }
        out
    }
}

fn rest_chain(c: &crate::config::Chain, pose: &dyn Pose) -> Option<ChainState> {
    let mut world = pose.parent_world(&c.joints.first()?.node)?;
    let mut joints = Vec::new();
    for w in c.joints.windows(2) {
        let (j, t) = (&w[0], &w[1]);
        world = world.then(&pose.local(&j.node)?);
        let tl = pose.local(&t.node)?.pos;
        let length = norm(tl);
        let axis = if length > 1e-6 { scale(tl, 1.0 / length) } else { [0.0, 0.0, -1.0] };
        let tail = world.point(tl);
        if !finite3(tail) {
            return None;
        }
        joints.push(JointState { node: j.node.clone(), stiffness: j.stiffness, gravity: j.gravity, drag: j.drag, radius: j.radius, axis, length: length.max(1e-6), tail, prev: tail });
    }
    Some(ChainState { joints, colliders: c.colliders.clone() })
}

/// The rotations the chain's tails give now, without stepping.
fn current(chain: &ChainState, pose: &dyn Pose) -> Option<Vec<(String, [f32; 4])>> {
    let mut parent = pose.parent_world(&chain.joints.first()?.node)?;
    let mut out = Vec::new();
    for j in &chain.joints {
        let rest = pose.local(&j.node)?;
        let (local, world) = aim(&parent, &rest, j, j.tail);
        out.push((j.node.clone(), local));
        parent = world;
    }
    out.iter().all(|(_, q)| q.iter().all(|v| v.is_finite())).then_some(out)
}

/// The joint's local rotation turning its rest axis toward `tail`, and its new world.
fn aim(parent: &Affine, rest: &Affine, j: &JointState, tail: [f32; 3]) -> ([f32; 4], Affine) {
    let world = parent.then(rest);
    let to = rotate(qconj(world.rot), sub(tail, world.pos));
    let turn = from_to(j.axis, normalize(to));
    let local = qnorm(qmul(rest.rot, turn));
    (local, Affine { rot: qmul(parent.rot, local), pos: world.pos, scale: world.scale })
}

fn step_chain(chain: &mut ChainState, rig: &Rig, pose: &dyn Pose, wind: [f32; 3], shoves: &[Shove]) -> Option<Option<Vec<(String, [f32; 4])>>> {
    let mut parent = pose.parent_world(&chain.joints.first()?.node)?;
    let colliders: Vec<(Shape, Affine)> = chain
        .colliders
        .iter()
        .flat_map(|&g| rig.collider_groups.get(g).into_iter().flatten())
        .filter_map(|c| Some((c.shape, pose.world(&c.node)?)))
        .collect();
    let mut out = Vec::new();
    for j in chain.joints.iter_mut() {
        let rest = pose.local(&j.node)?;
        let world = parent.then(&rest);
        let head = world.pos;
        let length = j.length * world.scale;
        let mut inertia = scale(sub(j.tail, j.prev), 1.0 - j.drag);
        for s in shoves {
            let d = norm(sub(s.point, j.tail));
            let fall = if s.reach > 0.0 { (1.0 - d / s.reach).max(0.0) } else { 0.0 };
            inertia = add(inertia, scale(s.dv, STEP * rig.impulse * fall));
        }
        let pull = scale(rotate(world.rot, j.axis), j.stiffness * STEP);
        let outer = scale(add(scale(GRAVITY_DIR, j.gravity), scale(wind, rig.wind)), STEP);
        let mut next = add(add(j.tail, inertia), add(pull, outer));
        next = add(head, scale(normalize(sub(next, head)), length));
        // Pushing out of one shape and back to bone length can leave the tail inside it
        // (or another): repeat until it is out of all, a few passes at most [design;
        // three-vrm pushes once].
        for _ in 0..COLLISION_PASSES {
            let mut moved = false;
            for (shape, at) in &colliders {
                let (a, b, r) = match *shape {
                    Shape::Sphere { offset, radius } => {
                        let c = at.point(offset);
                        (c, c, radius * at.scale)
                    }
                    Shape::Capsule { offset, tail, radius } => (at.point(offset), at.point(tail), radius * at.scale),
                };
                let keep = r + j.radius * world.scale;
                for _ in 0..COLLISION_PASSES {
                    let near = closest_on_segment(a, b, next);
                    let away = sub(next, near);
                    let d = norm(away);
                    if d >= keep - 1e-4 {
                        break;
                    }
                    let dir = if d > 1e-6 { scale(away, 1.0 / d) } else { normalize(sub(next, head)) };
                    // A little past the surface, so the return to bone length lands outside.
                    next = add(near, scale(dir, keep + (keep - d) * 0.5));
                    next = add(head, scale(normalize(sub(next, head)), length));
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        if !finite3(next) {
            return Some(None);
        }
        j.prev = j.tail;
        j.tail = next;
        let (local, w) = aim(&parent, &rest, j, next);
        out.push((j.node.clone(), local));
        parent = w;
    }
    Some(out.iter().all(|(_, q)| q.iter().all(|v| v.is_finite())).then_some(out))
}

fn finite_or_identity(q: [f32; 4]) -> [f32; 4] {
    if q.iter().all(|v| v.is_finite()) {
        q
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn finite3(v: [f32; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let n = norm(a);
    if n > 1e-9 {
        scale(a, 1.0 / n)
    } else {
        [0.0, 0.0, -1.0]
    }
}
fn closest_on_segment(a: [f32; 3], b: [f32; 3], p: [f32; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let l = dot(ab, ab);
    if l < 1e-12 {
        return a;
    }
    add(a, scale(ab, (dot(sub(p, a), ab) / l).clamp(0.0, 1.0)))
}
fn qmul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]
}
fn qconj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}
fn qnorm(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-9 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}
fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[3])), cross(u, t))
}
/// The shortest rotation taking unit `a` to unit `b`.
fn from_to(a: [f32; 3], b: [f32; 3]) -> [f32; 4] {
    let d = dot(a, b);
    if d < -0.999_999 {
        let mut axis = cross([1.0, 0.0, 0.0], a);
        if norm(axis) < 1e-6 {
            axis = cross([0.0, 1.0, 0.0], a);
        }
        let axis = normalize(axis);
        return [axis[0], axis[1], axis[2], 0.0];
    }
    let c = cross(a, b);
    qnorm([c[0], c[1], c[2], 1.0 + d])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Chain, Collider, Joint, Rig, Shape};
    use std::collections::HashMap;

    /// A test skeleton: "Root" at `root`, then the chain's joints, each `len` along `dir`
    /// from the one before, all at rest (identity rotations).
    struct TestPose {
        root: [f32; 3],
        dir: [f32; 3],
        len: f32,
        joints: Vec<String>,
        extra: HashMap<String, Affine>,
    }

    impl Pose for TestPose {
        fn world(&self, node: &str) -> Option<Affine> {
            if node == "Root" {
                return Some(Affine { rot: [0.0, 0.0, 0.0, 1.0], pos: self.root, scale: 1.0 });
            }
            self.extra.get(node).copied()
        }
        fn parent_world(&self, node: &str) -> Option<Affine> {
            (self.joints.first().map(String::as_str) == Some(node)).then(|| self.world("Root")).flatten()
        }
        fn local(&self, node: &str) -> Option<Affine> {
            let i = self.joints.iter().position(|j| j == node)?;
            let pos = if i == 0 { [0.0; 3] } else { [self.dir[0] * self.len, self.dir[1] * self.len, self.dir[2] * self.len] };
            Some(Affine { rot: [0.0, 0.0, 0.0, 1.0], pos, scale: 1.0 })
        }
    }

    fn rig(stiffness: f32, gravity: f32, drag: f32, colliders: Vec<Vec<Collider>>) -> Rig {
        let joints = (1..=3).map(|i| Joint { node: format!("J{i}"), stiffness, gravity, drag, radius: 1.0 }).collect();
        let groups = (0..colliders.len()).collect();
        Rig { chains: vec![Chain { name: "C".into(), joints, colliders: groups }], collider_groups: colliders, wind: 1.0, impulse: 1.0 }
    }

    fn pose(dir: [f32; 3]) -> TestPose {
        TestPose { root: [0.0; 3], dir, len: 10.0, joints: vec!["J1".into(), "J2".into(), "J3".into()], extra: HashMap::new() }
    }

    const STILL: Forces = Forces { wind: [0.0; 3], shoves: Vec::new() };
    const DOWN: [f32; 3] = [0.0, 0.0, -1.0];
    const SIDE: [f32; 3] = [1.0, 0.0, 0.0];

    fn angle(q: [f32; 4]) -> f32 {
        2.0 * q[3].abs().min(1.0).acos()
    }

    fn tip(sim: &Sim) -> [f32; 3] {
        sim.tails().last().unwrap().1
    }

    fn run(sim: &mut Sim, p: &TestPose, f: &Forces, secs: f32, dt: f32) -> Vec<(String, [f32; 4])> {
        let mut out = Vec::new();
        for _ in 0..(secs / dt).round() as usize {
            out = sim.step(dt, p, f);
        }
        out
    }

    #[test]
    fn rest_stays_at_rest() {
        let p = pose(DOWN);
        let mut sim = Sim::new(rig(70.0, 0.0, 0.4, vec![]));
        let rots = run(&mut sim, &p, &STILL, 4.0, 1.0 / 30.0);
        assert_eq!(rots.len(), 2, "two simulated joints: the last is a tip");
        for (n, q) in rots {
            assert!(angle(q) < 1e-4, "{n} turned {}", angle(q));
        }
    }

    #[test]
    fn gravity_droops_a_soft_chain() {
        let p = pose(SIDE);
        let mut sim = Sim::new(rig(7.0, 70.0, 0.4, vec![]));
        run(&mut sim, &p, &STILL, 4.0, 1.0 / 30.0);
        assert!(tip(&sim)[2] < -1.0, "tip at {:?}", tip(&sim));
    }

    #[test]
    fn a_moved_parent_lags_then_settles() {
        let mut p = pose(DOWN);
        let mut sim = Sim::new(rig(70.0, 0.0, 0.4, vec![]));
        run(&mut sim, &p, &STILL, 1.0, 1.0 / 30.0);
        p.root = [20.0, 0.0, 0.0];
        let first = sim.step(1.0 / 30.0, &p, &STILL);
        assert!(angle(first[0].1) * 10.0 > 1.0, "J1 lag {} units", angle(first[0].1) * 10.0);
        let last = run(&mut sim, &p, &STILL, 2.0, 1.0 / 30.0);
        assert!(angle(last[0].1) < 0.01, "J1 still {} rad off after 2 s", angle(last[0].1));
    }

    #[test]
    fn colliders_keep_the_tip_out() {
        let ball = Collider { node: "Ball".into(), shape: Shape::Sphere { offset: [0.0; 3], radius: 4.0 } };
        let rod = Collider { node: "Ball".into(), shape: Shape::Capsule { offset: [0.0, 0.0, 6.0], tail: [0.0, 6.0, 6.0], radius: 3.0 } };
        let mut p = pose(DOWN);
        p.extra.insert("Ball".into(), Affine { rot: [0.0, 0.0, 0.0, 1.0], pos: [6.0, 0.0, -18.0], scale: 1.0 });
        let mut sim = Sim::new(rig(7.0, 0.0, 0.1, vec![vec![ball, rod]]));
        sim.step(1.0 / 30.0, &p, &STILL);
        p.root = [12.0, 0.0, 0.0]; // the tails swing from x 0 to 12, through the ball and the rod
        for _ in 0..90 {
            sim.step(1.0 / 30.0, &p, &STILL);
            for (n, t) in sim.tails() {
                let c = [6.0, 0.0, -18.0];
                let d = ((t[0] - c[0]).powi(2) + (t[1] - c[1]).powi(2) + (t[2] - c[2]).powi(2)).sqrt();
                assert!(d >= 4.0 + 1.0 - 1e-3, "{n} inside the ball: {d}");
                // The capsule from (6, 0, -12) to (6, 6, -12): distance to the segment.
                let y = t[1].clamp(0.0, 6.0);
                let e = ((t[0] - 6.0).powi(2) + (t[1] - y).powi(2) + (t[2] + 12.0).powi(2)).sqrt();
                assert!(e >= 3.0 + 1.0 - 1e-3, "{n} inside the capsule: {e}");
            }
        }
    }

    #[test]
    fn wind_pushes_downwind() {
        let p = pose(DOWN);
        let mut sim = Sim::new(rig(70.0, 0.0, 0.4, vec![]));
        run(&mut sim, &p, &Forces { wind: [70.0, 0.0, 0.0], shoves: vec![] }, 2.0, 1.0 / 30.0);
        assert!(tip(&sim)[0] > 1.0, "tip at {:?}", tip(&sim));
    }

    #[test]
    fn a_shove_decays() {
        let p = pose(DOWN);
        let mut sim = Sim::new(rig(70.0, 0.0, 0.4, vec![]));
        run(&mut sim, &p, &STILL, 1.0, 1.0 / 30.0);
        let rest = tip(&sim);
        let off = |s: &Sim| {
            let t = tip(s);
            ((t[0] - rest[0]).powi(2) + (t[1] - rest[1]).powi(2) + (t[2] - rest[2]).powi(2)).sqrt()
        };
        sim.step(1.0 / 30.0, &p, &Forces { wind: [0.0; 3], shoves: vec![Shove { point: [0.0, 0.0, -10.0], dv: [0.0, 300.0, 0.0], reach: 70.0 }] });
        let mut peak = off(&sim);
        for _ in 0..10 {
            sim.step(1.0 / 30.0, &p, &STILL);
            peak = peak.max(off(&sim));
        }
        assert!(peak > 1.0, "peak {peak}");
        run(&mut sim, &p, &STILL, 3.0, 1.0 / 30.0);
        assert!(off(&sim) < peak * 0.01, "still {} of peak {peak}", off(&sim));
    }

    #[test]
    fn frame_rate_independent() {
        let p = pose(SIDE);
        let mut a = Sim::new(rig(7.0, 70.0, 0.4, vec![]));
        let mut b = Sim::new(rig(7.0, 70.0, 0.4, vec![]));
        run(&mut a, &p, &STILL, 4.0, 1.0 / 30.0);
        run(&mut b, &p, &STILL, 4.0, 1.0 / 60.0);
        for ((_, x), (_, y)) in a.tails().into_iter().zip(b.tails()) {
            for k in 0..3 {
                assert!((x[k] - y[k]).abs() < 1e-3, "{x:?} vs {y:?}");
            }
        }
    }

    #[test]
    fn reset_snaps_to_rest() {
        let mut p = pose(DOWN);
        let mut sim = Sim::new(rig(70.0, 0.0, 0.4, vec![]));
        sim.step(1.0 / 30.0, &p, &STILL);
        p.root = [500.0, 0.0, 0.0];
        sim.reset(&p);
        for (n, q) in sim.step(1.0 / 30.0, &p, &STILL) {
            assert!(angle(q) < 1e-4, "{n} turned {}", angle(q));
        }
    }

    #[test]
    fn bad_input_never_escapes() {
        let mut p = pose(DOWN);
        let mut sim = Sim::new(rig(70.0, 70.0, 0.4, vec![]));
        let finite = |r: &[(String, [f32; 4])]| r.iter().all(|(_, q)| q.iter().all(|v| v.is_finite()));
        assert!(finite(&sim.step(f32::NAN, &p, &STILL)));
        assert!(finite(&sim.step(10.0, &p, &STILL)));
        assert!(finite(&sim.step(0.0, &p, &STILL)));
        p.root = [f32::NAN, 0.0, 0.0];
        assert!(finite(&sim.step(1.0 / 30.0, &p, &STILL)));
        assert!(sim.tails().iter().all(|(_, t)| t.iter().all(|v| v.is_finite())));
    }
}
