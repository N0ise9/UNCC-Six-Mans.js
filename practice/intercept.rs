//! Batch the observation estimates in neural_intercept.py and neural_pressure._read.
//! RocketSim still advances the field. Live forecasts stay on the Python path.

const HORIZON: f64 = 3.0;
const RADIUS: f64 = 145.0;
const MAX_CARS: u32 = 6;
type Motion = [f64; 6]; // x, y, z, vx, vy, vz
type Car = [f64; 11]; // Motion, yaw, boost, grounded, pitch, roll
type Hit = [f64; 11]; // time, Motion, closure, nose, normalized time, miss
type Sample = (f64, Motion);

fn norm(x: f64, y: f64, z: f64) -> f64 {
    (x * x + y * y + z * z).sqrt()
}

fn flight(ball: Motion, step: f64, path: &mut [Sample]) -> usize {
    let [mut x, mut y, mut z, mut vx, mut vy, mut vz] = ball;
    let mut t = 0.0;
    path[0] = (t, ball);
    let mut n = 1;
    while t < HORIZON {
        let dt = (HORIZON - t).min(if t < 0.25 { 0.04 } else { step });
        t += dt;
        x += dt * vx;
        y += dt * vy;
        z += dt * (vz - 325.0 * dt);
        vz -= 650.0 * dt;
        let drag = 1.0 - 0.03 * dt;
        vx *= drag;
        vy *= drag;
        if z < 93.0 {
            if vz < -110.0 {
                z = 93.0 + 0.6 * (93.0 - z);
                vz *= -0.6;
            } else {
                z = 93.0;
                vz = 0.0;
            }
        } else if z > 1955.0 {
            z = 1955.0 - 0.6 * (z - 1955.0);
            vz = -0.6 * vz.abs();
        }
        if x.abs() > 4003.0 {
            vx = -(0.6 * vx.abs()).copysign(x);
            x = (4003.0 - 0.6 * (x.abs() - 4003.0)).copysign(x);
        }
        if y.abs() > 5027.0 && (x.abs() > 800.0 || z > 550.0) {
            vy = -(0.6 * vy.abs()).copysign(y);
            y = (5027.0 - 0.6 * (y.abs() - 5027.0)).copysign(y);
        }
        let excess = x.abs() + y.abs() - 7932.0;
        if excess > 0.0 {
            let (sx, sy) = (x.signum(), y.signum());
            let normal = 0.8 * (vx * sx + vy * sy).max(0.0);
            x -= 0.8 * excess * sx;
            y -= 0.8 * excess * sy;
            vx -= normal * sx;
            vy -= normal * sy;
        }
        path[n] = (t, [x, y, z, vx, vy, vz]);
        n += 1;
        if y.abs() >= 5213.0 {
            break;
        }
    }
    n
}

fn drive(speed: f64, seconds: f64, fuel: f64) -> f64 {
    if seconds <= 0.0 {
        return 0.0;
    }
    let accel = 990.0 + 0.65 * (1400.0 - speed).max(0.0);
    let burn = seconds.min(fuel).min((2300.0 - speed) / accel);
    let coast = seconds - burn;
    let mut distance = speed * seconds + accel * burn * (seconds - 0.5 * burn);
    if coast > 0.0 {
        distance += (1410.0 - speed - accel * burn).max(0.0) * (coast + (-coast).exp() - 1.0);
    }
    distance
}

fn intercept(car: Car, path: &[Sample]) -> Sample {
    let [x, y, z, vx, vy, vz, yaw, boost, grounded, pitch, roll] = car;
    let (fx, fy) = (yaw.cos(), yaw.sin());
    let speed = norm(vx, vy, 0.0);
    let fuel = boost.max(0.0) * 0.03;
    let half_accel = 0.5 * ((1600.0 - speed).max(0.0) + if fuel > 0.0 { 1000.0 } else { 0.0 });
    let flying = grounded == 0.0 || z > 65.0;
    let land = (vz + (vz * vz + 1300.0 * (z - 17.0).max(0.0)).sqrt()) / 650.0;
    let recover = land + 0.12 * (1.0 - pitch.cos() * roll.cos());
    let (ax, ay, az) = (fx * pitch.cos(), fy * pitch.cos(), pitch.sin());
    for &(t, point) in path {
        let [bx, by, bz, ..] = point;
        let (mut dx, mut dy, dz) = (bx - x, by - y, bz - z);
        if dx * dx + dy * dy + dz * dz > (2300.0 * t + RADIUS).powi(2) {
            continue;
        }
        let mut run = t;
        if flying {
            if t <= land {
                let (rx, ry, rz) = (dx - vx * t, dy - vy * t, dz - (vz - 325.0 * t) * t);
                let gap = norm(rx, ry, rz);
                if gap > RADIUS {
                    let facing = (rx * ax + ry * ay + rz * az) / gap;
                    let thrust = (t - 0.24 * (1.0 - facing)).max(0.0);
                    let burn = fuel.min(thrust);
                    if gap > RADIUS + 1058.0 * burn * (thrust - 0.5 * burn) {
                        continue;
                    }
                }
                return (t, point);
            }
            dx -= vx * land;
            dy -= vy * land;
            run -= recover;
            if run < 0.0 {
                continue;
            }
        }
        let gap = norm(dx, dy, 0.0);
        if gap > RADIUS + run * (speed + half_accel * run) {
            continue;
        }
        if speed > 300.0
            && run < 1.35
            && norm(dx - vx * run, dy - vy * run, 0.0) > RADIUS + 1750.0 * run * run
        {
            continue;
        }
        // Reserve fuel needed for a jump and climb before a ground approach.
        let mut available = fuel;
        if bz > 150.0 {
            let u = run.min(1.34 + fuel * 1058.0 / 650.0);
            let hold = u.min(0.2);
            let height = (292.0 - 325.0 * u) * u
                + 1458.0 * hold * (u - 0.5 * hold)
                + 292.0 * (u - 0.23).max(0.0);
            let extra = bz - 150.0 - height;
            if extra > 0.0 {
                let climb = (u - 0.18).max(0.0);
                let burn = fuel.min(climb);
                if extra > 1058.0 * burn * (climb - 0.5 * burn) {
                    continue;
                }
                available -= climb - (climb * climb - 2.0 * extra / 1058.0).max(0.0).sqrt();
            }
        }
        if gap > RADIUS {
            let closing = (dx * vx + dy * vy) / gap;
            let turn = (dx * fy - dy * fx).atan2(dx * fx + dy * fy).abs() * (0.19 + speed / 9500.0);
            let braking = (-closing).max(0.0) / 3500.0;
            let distance = drive(
                closing.clamp(0.0, 2300.0),
                run - turn.max(braking),
                available,
            );
            if gap + 1750.0 * braking * braking > RADIUS + distance
                && (closing <= 0.0 || norm(dx - vx * run, dy - vy * run, 0.0) > RADIUS)
            {
                continue;
            }
        }
        return (t, point);
    }
    (HORIZON, path[path.len() - 1].1)
}

fn awareness(car: Car, ball: Motion, hit: Sample) -> Hit {
    let [x, y, z, vx, vy, vz, yaw, _, grounded, pitch, _] = car;
    let (dx, dy, dz) = (ball[0] - x, ball[1] - y, ball[2] - z);
    let (rx, ry, rz) = (vx - ball[3], vy - ball[4], vz - ball[5]);
    let gap = norm(dx, dy, dz).max(1.0);
    let dot = dx * rx + dy * ry + dz * rz;
    let closure = (dot / (4600.0 * gap)).clamp(-1.0, 1.0);
    let nose = (pitch.cos() * (yaw.cos() * dx + yaw.sin() * dy) + pitch.sin() * dz) / gap;
    let t = (dot / (rx * rx + ry * ry + rz * rz).max(1.0)).clamp(0.0, 1.5);
    let bz = (ball[2] + t * (ball[5] - 325.0 * t)).max(93.0);
    let cz = if grounded != 0.0 {
        z
    } else {
        (z + t * (vz - 325.0 * t)).max(17.0)
    };
    let miss = norm(dx - t * rx, dy - t * ry, bz - cz);
    let (time, [px, py, pz, ux, uy, uz]) = hit;
    [
        time,
        px,
        py,
        pz,
        ux,
        uy,
        uz,
        closure,
        nose,
        time / HORIZON,
        (miss / 2200.0).min(1.0),
    ]
}

/// # Safety
/// Input points to one Motion, the step and count Cars. Output has room for
/// count Hits. Buffers use packed native-endian doubles with no alignment
/// requirement. All data is copied in this call. No pointers are retained.
#[no_mangle]
pub unsafe extern "C" fn norm_race(input: *const f64, count: u32, output: *mut Hit) -> u32 {
    if input.is_null() || output.is_null() || !(1..=MAX_CARS).contains(&count) {
        return 0;
    }
    let ball = input.cast::<Motion>().read_unaligned();
    let step = input.add(6).read_unaligned();
    if step != 0.04 && step != 0.08 {
        return 0;
    }
    let cars = input.add(7).cast::<Car>();
    // At most 75 steps of 40 ms, plus the initial position and a final
    // fractional slice if floating-point accumulation falls short.
    let mut path = [(0.0, [0.0; 6]); 77];
    let n = flight(ball, step, &mut path);
    for i in 0..count as usize {
        let car = cars.add(i).read_unaligned();
        let hit = awareness(car, ball, intercept(car, &path[..n]));
        if !hit.iter().all(|x| x.is_finite()) {
            return 0;
        }
        output.add(i).write_unaligned(hit);
    }
    count
}
