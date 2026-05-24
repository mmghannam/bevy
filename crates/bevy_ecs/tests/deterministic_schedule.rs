//! Tests for `ScheduleBuildSettings::deterministic` on the multi-threaded executor.
//!
//! With the setting enabled, systems with conflicting access and no ordering between
//! them (ambiguities) are forced to execute — and to evaluate their run conditions — in
//! ascending (topological) index order, so the schedule's results are deterministic
//! regardless of system timing. Non-conflicting systems still run in parallel.
//!
//! Each "*_is_nondeterministic" test demonstrates the race the setting fixes; it needs a
//! genuinely multi-threaded pool, so it is skipped when only one thread is available. The
//! "*_in_det_mode" tests assert the setting collapses every race to a single outcome and
//! are robust regardless of thread count.
//!
//! Timing variation is simulated deterministically: each system sleeps a pseudo-random
//! amount derived from a per-run seed, so the executor sees many different completion
//! orders without relying on a flaky real-world race.

#![cfg(feature = "multi_threaded")]

use std::collections::BTreeSet;
use std::time::Duration;

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{MultiThreadedExecutor, ScheduleBuildSettings};
use bevy_tasks::{ComputeTaskPool, TaskPoolBuilder};

#[derive(Resource, Clone, Copy)]
struct Seed(u64);

fn jitter(seed: u64, id: u32) -> Duration {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(id).wrapping_mul(0x12345);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    Duration::from_nanos(x % 2_000_000)
}

/// A small pool maximizes starvation/interleaving for the graphs below.
fn pool_threads() -> usize {
    ComputeTaskPool::get_or_init(|| TaskPoolBuilder::new().num_threads(3).build()).thread_num()
}

fn det_schedule(deterministic: bool) -> Schedule {
    let mut schedule = Schedule::default();
    schedule.set_executor(MultiThreadedExecutor::new());
    schedule.set_build_settings(ScheduleBuildSettings {
        deterministic,
        ..ScheduleBuildSettings::default()
    });
    schedule
}

const RUNS: u64 = 400;

// ---------------------------------------------------------------------------
// Commands already apply in topological order (ApplyDeferred is exclusive), so the
// setting must not change that.
// ---------------------------------------------------------------------------

#[derive(Resource, Default)]
struct Log(Vec<u32>);

fn producer(id: u32) -> impl FnMut(Res<Seed>, Commands) + Clone {
    move |seed: Res<Seed>, mut commands: Commands| {
        std::thread::sleep(jitter(seed.0, id));
        commands.queue(move |w: &mut World| w.resource_mut::<Log>().0.push(id));
    }
}

fn run_commands(seed: u64, deterministic: bool) -> Vec<u32> {
    let mut world = World::new();
    world.init_resource::<Log>();
    world.insert_resource(Seed(seed));

    let mut schedule = det_schedule(deterministic);
    schedule.add_systems(producer(0));
    schedule.add_systems(producer(1));
    schedule.add_systems((producer(2), producer(3)).chain());
    schedule.add_systems((producer(4), producer(5), producer(6)).chain());
    schedule.add_systems(producer(7));

    schedule.run(&mut world);
    world.resource::<Log>().0.clone()
}

#[test]
fn command_apply_order_is_deterministic() {
    pool_threads();
    let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_commands(seed, false));
        seen.insert(run_commands(seed, true));
    }
    assert_eq!(seen.len(), 1, "command apply order should be deterministic");
}

// ---------------------------------------------------------------------------
// Conflicting direct access (`ResMut`) with no ordering.
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct Val(i64);

fn gate(id: u32) -> impl FnMut(Res<Seed>) + Clone {
    move |seed: Res<Seed>| std::thread::sleep(jitter(seed.0, id))
}

fn run_ambiguous(seed: u64, deterministic: bool) -> i64 {
    let mut world = World::new();
    world.insert_resource(Val(1));
    world.insert_resource(Seed(seed));

    let mut schedule = det_schedule(deterministic);
    schedule.add_systems((gate(100), (|mut v: ResMut<Val>| v.0 = v.0 * 2 + 1)).chain());
    schedule.add_systems((gate(200), (|mut v: ResMut<Val>| v.0 *= 3)).chain());

    schedule.run(&mut world);
    world.resource::<Val>().0
}

#[test]
fn ambiguous_direct_access_is_nondeterministic() {
    if pool_threads() < 2 {
        return;
    }
    let mut seen: BTreeSet<i64> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_ambiguous(seed, false));
    }
    assert!(seen.len() > 1, "expected non-determinism, got {seen:?}");
}

#[test]
fn ambiguous_direct_access_is_deterministic_in_det_mode() {
    let mut seen: BTreeSet<i64> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_ambiguous(seed, true));
    }
    assert_eq!(seen.len(), 1, "deterministic setting should fix the result");
}

// ---------------------------------------------------------------------------
// A per-system run condition that reads state another system writes.
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct Ready(bool);

#[derive(Resource)]
struct DidRun(bool);

fn set_ready(mut r: ResMut<Ready>) {
    r.0 = true;
}
fn do_thing(mut d: ResMut<DidRun>) {
    d.0 = true;
}
fn ready_cond(r: Res<Ready>) -> bool {
    r.0
}

fn run_condition_race(seed: u64, deterministic: bool) -> bool {
    let mut world = World::new();
    world.insert_resource(Ready(false));
    world.insert_resource(DidRun(false));
    world.insert_resource(Seed(seed));

    let mut schedule = det_schedule(deterministic);
    schedule.add_systems((gate(100), set_ready).chain());
    schedule.add_systems((gate(200), do_thing.run_if(ready_cond)).chain());

    schedule.run(&mut world);
    world.resource::<DidRun>().0
}

#[test]
fn run_condition_evaluation_is_nondeterministic() {
    if pool_threads() < 2 {
        return;
    }
    let mut seen: BTreeSet<bool> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_condition_race(seed, false));
    }
    assert!(
        seen.len() > 1,
        "expected the condition to race, got {seen:?}"
    );
}

#[test]
fn run_condition_evaluation_is_deterministic_in_det_mode() {
    let mut seen: BTreeSet<bool> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_condition_race(seed, true));
    }
    assert_eq!(
        seen.len(),
        1,
        "deterministic setting should fix condition order"
    );
}

// ---------------------------------------------------------------------------
// A system-set run condition (evaluated lazily by the set's first member).
// ---------------------------------------------------------------------------

#[derive(SystemSet, Clone, PartialEq, Eq, Hash, Debug)]
struct Gated;

fn run_set_condition_race(seed: u64, deterministic: bool) -> bool {
    let mut world = World::new();
    world.insert_resource(Ready(false));
    world.insert_resource(DidRun(false));
    world.insert_resource(Seed(seed));

    let mut schedule = det_schedule(deterministic);
    schedule.configure_sets(Gated.run_if(ready_cond));
    schedule.add_systems((gate(100), set_ready).chain());
    schedule.add_systems((gate(300), do_thing.in_set(Gated)).chain());

    schedule.run(&mut world);
    world.resource::<DidRun>().0
}

#[test]
fn set_condition_evaluation_is_nondeterministic() {
    if pool_threads() < 2 {
        return;
    }
    let mut seen: BTreeSet<bool> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_set_condition_race(seed, false));
    }
    assert!(
        seen.len() > 1,
        "expected the set condition to race, got {seen:?}"
    );
}

#[test]
fn set_condition_evaluation_is_deterministic_in_det_mode() {
    let mut seen: BTreeSet<bool> = BTreeSet::new();
    for seed in 0..RUNS {
        seen.insert(run_set_condition_race(seed, true));
    }
    assert_eq!(
        seen.len(),
        1,
        "deterministic setting should fix set-condition order"
    );
}
