//! Gusts [design: owner decision 2026-12-15, "wind isn't a constant steady thing, it
//! gusts and dies out naturally over time"]. The weather gives a mean wind, a direction
//! and a 0-1 strength; [`Gusts`] varies it with smooth, seeded noise: its strength runs
//! from lulls of 0.2x to gusts of 1.8x the mean, each change taking 1 to 4 s, and its
//! direction wanders within 25 degrees either side. The push on a chain grows with the
//! strength squared (air drag), as game units per second (the solver's `Forces::wind`).

/// The push of a mean wind of strength 1, game units per second: it bends a hair joint
/// of VRM stiffness 1 (70) about 30 degrees [design, tuned by the test
/// `wind_force_bends_about_30_degrees`].
pub const WIND_FORCE: f32 = 40.4;
const LULL: f32 = 0.2;
const GUST: f32 = 1.8;
const TURN_DEG: f32 = 25.0;
const SHORTEST: f32 = 1.0;
const LONGEST: f32 = 4.0;

/// One smooth noise channel: values in 0..1 at points 1 to 4 s apart, eased between.
#[derive(Debug, Clone)]
struct Channel {
    rng: u64,
    start: f32,
    from: f32,
    to: f32,
    span: f32,
    seed: u64,
}

impl Channel {
    fn new(seed: u64) -> Channel {
        let mut c = Channel { rng: seed, start: 0.0, from: 0.0, to: 0.0, span: 1.0, seed };
        c.restart();
        c
    }
    fn restart(&mut self) {
        self.rng = self.seed;
        self.start = 0.0;
        self.from = self.next();
        self.to = self.next();
        self.span = SHORTEST + (LONGEST - SHORTEST) * self.next();
    }
    /// splitmix64, as a value in 0..1.
    fn next(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
    fn at(&mut self, t: f32) -> f32 {
        if t < self.start {
            self.restart();
        }
        while t >= self.start + self.span {
            self.start += self.span;
            self.from = self.to;
            self.to = self.next();
            self.span = SHORTEST + (LONGEST - SHORTEST) * self.next();
        }
        let x = ((t - self.start) / self.span).clamp(0.0, 1.0);
        let e = x * x * (3.0 - 2.0 * x);
        self.from + (self.to - self.from) * e
    }
}

/// An actor's gusts: give each actor its own seed so they do not sway in step.
#[derive(Debug, Clone)]
pub struct Gusts {
    strength: Channel,
    angle: Channel,
}

impl Gusts {
    pub fn new(seed: u64) -> Gusts {
        Gusts { strength: Channel::new(seed ^ 0x5157_4E44), angle: Channel::new(seed.rotate_left(17) ^ 0xA261_E5) }
    }

    /// The wind's push at time `t` (seconds, any start), for the weather's mean
    /// direction (horizontal) and strength (0-1). Not finite in, nothing out.
    pub fn sample(&mut self, t: f32, mean_dir: [f32; 3], mean_strength: f32) -> [f32; 3] {
        if !(t.is_finite() && mean_strength.is_finite() && mean_strength > 0.0) || !mean_dir.iter().all(|v| v.is_finite()) {
            return [0.0; 3];
        }
        let flat = [mean_dir[0], mean_dir[1]];
        let n = (flat[0] * flat[0] + flat[1] * flat[1]).sqrt();
        if n < 1e-6 {
            return [0.0; 3];
        }
        let s = mean_strength * (LULL + (GUST - LULL) * self.strength.at(t));
        let turn = (TURN_DEG * (2.0 * self.angle.at(t) - 1.0)).to_radians();
        let (sin, cos) = turn.sin_cos();
        let (x, y) = (flat[0] / n, flat[1] / n);
        let f = s * s * WIND_FORCE;
        [(x * cos - y * sin) * f, (x * sin + y * cos) * f, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Chain, Joint, Rig};
    use crate::solver::{Affine, Forces, Pose, Sim};

    const EAST: [f32; 3] = [1.0, 0.0, 0.0];

    fn series(seed: u64, secs: f32) -> Vec<[f32; 3]> {
        let mut g = Gusts::new(seed);
        (0..(secs * 30.0) as usize).map(|i| g.sample(i as f32 / 30.0, EAST, 1.0)).collect()
    }

    fn len(v: [f32; 3]) -> f32 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    #[test]
    fn within_bounds() {
        for v in series(7, 600.0) {
            let k = len(v) / WIND_FORCE;
            assert!((0.2f32 * 0.2 - 1e-4..=1.8 * 1.8 + 1e-4).contains(&k), "strength² {k}");
            let deg = v[1].atan2(v[0]).to_degrees();
            assert!(deg.abs() <= 25.01, "angle {deg}");
            assert_eq!(v[2], 0.0);
        }
    }

    #[test]
    fn deterministic_per_seed() {
        assert_eq!(series(3, 30.0), series(3, 30.0));
        assert_ne!(series(3, 30.0), series(4, 30.0));
    }

    #[test]
    fn it_varies() {
        let s: Vec<f32> = series(11, 60.0).iter().map(|v| (len(*v) / WIND_FORCE).sqrt()).collect();
        let mean = s.iter().sum::<f32>() / s.len() as f32;
        let sd = (s.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / s.len() as f32).sqrt();
        assert!(sd > 0.15 * mean, "sd {sd} of mean {mean}");
    }

    #[test]
    fn zero_mean_is_still() {
        let mut g = Gusts::new(1);
        for i in 0..300 {
            assert_eq!(g.sample(i as f32 * 0.1, EAST, 0.0), [0.0; 3]);
        }
    }

    struct Hang;
    impl Pose for Hang {
        fn world(&self, _: &str) -> Option<Affine> {
            Some(Affine { rot: [0.0, 0.0, 0.0, 1.0], pos: [0.0; 3], scale: 1.0 })
        }
        fn parent_world(&self, n: &str) -> Option<Affine> {
            self.world(n)
        }
        fn local(&self, n: &str) -> Option<Affine> {
            let pos = if n == "A" { [0.0; 3] } else { [0.0, 0.0, -5.0] };
            Some(Affine { rot: [0.0, 0.0, 0.0, 1.0], pos, scale: 1.0 })
        }
    }

    #[test]
    fn wind_force_bends_about_30_degrees() {
        // A hair joint of VRM stiffness 1 (70 in game units), mean wind of strength 1.
        let joint = |n: &str| Joint { node: n.into(), stiffness: 70.0, gravity: 0.0, drag: 0.45, radius: 0.5 };
        let rig = Rig { chains: vec![Chain { name: "H".into(), joints: vec![joint("A"), joint("B")], colliders: vec![] }], collider_groups: vec![], wind: 1.0, impulse: 1.0 };
        let mut sim = Sim::new(rig);
        let mut q = [0.0; 4];
        for _ in 0..120 {
            q = sim.step(1.0 / 30.0, &Hang, &Forces { wind: [WIND_FORCE, 0.0, 0.0], shoves: vec![] })[0].1;
        }
        let deg = (2.0 * q[3].abs().min(1.0).acos()).to_degrees();
        assert!((20.0..=40.0).contains(&deg), "bent {deg} degrees");
    }
}
