// Python owns the tensors. No host staging or synchronization inside a rollout.
#include <cuda_runtime.h>
#include <rocketgpu/rocketgpu.h>
#include <rocketgpu/detail/car_ref.hpp>
#include <rocketgpu/detail/cuda_api.hpp>
#include <rocketgpu/detail/step.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rocketgpu;
namespace
{
    constexpr int ticks = 8;
    thread_local std::string error;

    void check(cudaError_t code)
    {
        if (code != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(code));
    }

    template <class F>
    const char *guard(F fn)
    {
        try
        {
            fn();
            check(cudaGetLastError());
            return nullptr;
        }
        catch (const std::exception &ex)
        {
            error = ex.what();
            return error.c_str();
        }
    }

    struct Driver
    {
        uint64_t last_touch;
        float brake;
        float pedal;
        uint8_t first_tick;
        uint8_t demos, victims, bumps, spent, demoed;
        float boost, pickup;
        uint64_t flip_start;

        // Default Soccar has no boost regeneration. Record actual positive
        // changes at physics cadence, excluding the spawn refill.
        template <class Car>
        __device__ void fuel(Car car, bool start)
        {
            if (start)
            {
                pickup = 0.f;
                spent = 0;
                flip_start = car.last_directional_flip_start;
            }
            else if (!demoed && !car.is_demoed)
            {
                float diff = float(car.boost) - boost;
                if (diff > .001f)
                    pickup += diff;
                spent |= diff < -.001f || car.is_boosting;
            }
            boost = car.boost;
            demoed = car.is_demoed;
        }

        // Match Simulation._observe: a continuous hit, even with one
        // physics tick of separation, is a single touch. Accumulate every
        // new contact over the eight substeps, including across windows.
        __device__ void observe(const BallHitInfo &hit, int tick)
        {
            if (!hit.is_valid)
                return;
            uint64_t now = hit.tick_count_when_hit;
            if (!first_tick && (last_touch == ~0ULL || now > last_touch + 2))
                first_tick = tick;
            last_touch = now;
        }
    };

    template <class T>
    struct Storage
    {
        T *ptr = nullptr;
        explicit Storage(size_t size) { check(cudaMalloc(&ptr, size * sizeof(T))); }
        ~Storage() { cudaFree(ptr); }
    };

    struct Fields
    {
        int count, cars;
        BatchSim sim;
        Storage<CarControls> controls;
        Storage<EnvCommand> commands;
        Storage<Driver> drivers;
        float *touch_tick = nullptr;
        float *events = nullptr;
        Fields(SimConfig cfg, ArenaLayout &arena, uint64_t seed)
            : count(cfg.env_count), cars(cfg.max_cars_per_env), sim(cfg, arena),
              controls(count * cars), commands(count), drivers(count * cars)
        {
            if (sim.config().boost_pad_count != 34)
                throw std::runtime_error("unexpected pad count");
            std::vector<int32_t> sizes(count, cars);
            std::vector<Team> teams(count * cars);
            for (int i = 0; i < count * cars; ++i)
                teams[i] = i % cars < cars / 2 ? Team::Blue : Team::Orange;
            sim.set_env_car_count(sizes.data(), sizes.size());
            sim.set_teams(teams.data(), teams.size());
            sim.reset_to_kickoff(seed);
            sim.synchronize();
        }
    };

    __device__ void store(float *dst, Vec3 v)
    {
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
    }

    __host__ __device__ Vec3 xyz(const float *src)
    {
        return Vec3(src[0], src[1], src[2]);
    }

    __host__ __device__ void pose(BallState &ball, const float *p)
    {
        ball.pos = xyz(p);
        ball.vel = xyz(p + 3);
        ball.ang_vel = xyz(p + 6);
    }

    __host__ __device__ void pose(CarState &car, const float *p)
    {
        car.pos = xyz(p);
        car.vel = xyz(p + 3);
        car.ang_vel = xyz(p + 6);
        car.basis_forward = xyz(p + 9);
        car.basis_right = xyz(p + 12);
        car.basis_up = xyz(p + 15);
        car.basis_authoritative = 1;
        car.boost = p[18];
        car.boost_amount = p[18] * .01f;
    }

    // Import public coordinates into the simulator's tiled storage, using
    // fresh grounded cars. Never retain a previous play's suspension.
    __global__ void load_device(DeviceView view, int n, int c, const float *starts)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n * c)
            return;
        int env = i / c;
        const float *p = starts + env * (9 + 19 * c);
        if (i % c == 0)
        {
            BallState ball{};
            pose(ball, p);
            view.ball_states[env] = ball;
        }
        CarState car{};
        pose(car, p + 9 + (i % c) * 19);
        detail::CarSpanFromBytes(view.car_states)[i] = car;
        const_cast<detail::WheelRuntimeState *>(view.wheel_runtime)[i] = detail::WheelRuntimeState{};
    }

    // Contiguous cars, balls, pads, scores, touches and final throttle.
    template <bool midpoint = false>
    __global__ void read_state(DeviceView view, int n, int c, Driver *drivers,
                               float *dst, bool initial, const uint8_t *reset, float *touch_tick,
                               float *events = nullptr)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n * c)
            return;
        int env = i / c;
        if (reset && !reset[env])
            return;
        auto car = detail::CarSpanFromBytes(view.car_states)[i];
        float *row = dst + i * 19;
        store(row, car.pos);
        store(row + 3, car.vel);
        store(row + 6, car.ang_vel);
        store(row + 9, car.basis_forward);
        store(row + 12, car.basis_up);
        row[15] = car.boost;
        row[16] = car.is_on_ground;
        row[17] = car.HasFlipOrJump();
        row[18] = car.is_demoed;
        if (!midpoint && (initial || reset || car.is_demoed))
            drivers[i].brake = 0.f;
        float *balls = dst + n * c * 19;
        float *pads = balls + n * 9;
        float *scores = pads + n * 34;
        float *touches = scores + n * 2;
        float *executed = touches + n * c;
        executed[i] = initial || reset ? 0.f : drivers[i].pedal;
        // A midpoint is a read-only sample. The next drive kernel observes
        // the same tick-4 contact and keeps the first touch across both halves.
        Driver sample = initial || reset ? Driver{~0ULL, 0.f, 0.f, 0} : drivers[i];
        if (!initial && !reset)
            sample.observe(car.ball_hit_info, midpoint ? ticks / 2 : ticks);
        touches[i] = sample.first_tick != 0;
        if (touch_tick)
            touch_tick[i] = sample.first_tick;
        if (events)
        {
            // The engine keeps wrapping per-opponent collision counters.
            // Differences agree through wraparound. Team bumps never count.
            int seat = i % c, start = seat < c / 2 ? c / 2 : 0;
            uint8_t demos = 0, victims = 0, bumps = 0;
            for (int other = start; other < start + c / 2; ++other)
            {
                int target = ((other - seat) & 7) - 1;
                auto rival = detail::CarSpanFromBytes(view.car_states)[env * c + other];
                demos += car.bump_event_demos[target];
                victims += rival.bump_event_demos[((seat - other) & 7) - 1];
                bumps += car.bump_event_bumps[target];
            }
            float *ev = events + 7 * i;
            if (initial || reset)
            {
                for (int j = 0; j < 7; ++j)
                    ev[j] = 0.f;
            }
            else
            {
                sample.fuel(car, false);
                ev[0] = uint8_t(demos - sample.demos);
                ev[1] = uint8_t(victims - sample.victims);
                ev[2] = uint8_t(bumps - sample.bumps);
                ev[3] = sample.pickup;
                ev[4] = car.last_directional_flip_start != ~0ULL &&
                        car.last_directional_flip_start != sample.flip_start;
                ev[5] = car.is_supersonic;
                ev[6] = sample.spent;
            }
            sample.demos = demos;
            sample.victims = victims;
            sample.bumps = bumps;
        }
        if (!midpoint)
        {
            sample.first_tick = 0;
            drivers[i] = sample;
        }
        if (i % c)
            return;
        auto &ball = view.ball_states[env];
        store(balls + env * 9, ball.pos);
        store(balls + env * 9 + 3, ball.vel);
        store(balls + env * 9 + 6, ball.ang_vel);
        scores[env * 2] = view.env_states[env].blue_score;
        scores[env * 2 + 1] = view.env_states[env].orange_score;
        for (int p = env * 34; p < (env + 1) * 34; ++p)
            pads[p] = view.boost_pad_states[p].cooldown;
    }

    __global__ void drive(int total, DeviceView view, const float *inputs,
                          Driver *driver, CarControls *out, int tick)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total)
            return;
        const float *x = inputs + i * 8;
        auto car = detail::CarSpanFromBytes(view.car_states)[i];
        driver[i].observe(car.ball_hit_info, tick);
        driver[i].fuel(car, tick == 0);
        CarControls a{x[0], x[1], x[2], x[3], x[4], uint8_t(x[5] > .5f),
                      uint8_t(x[6] > .5f), uint8_t(x[7] > .5f)};
        Vec3 v = car.vel, f = car.basis_forward;
        float speed = v.x * f.x + v.y * f.y + v.z * f.z;
        // Check each physics tick, as on CPU. Once stopped, the same
        // pedal requests proportional reverse instead of more full brakes.
        bool pulse = car.is_on_ground && !car.is_demoed && !a.jump && !a.boost && !a.handbrake &&
                     fabsf(speed) > 25 && speed * x[0] < 0 && fabsf(x[0]) < 1;
        float request = pulse ? fabsf(x[0]) + driver[i].brake : 0.f;
        int braking = int(request + .5f);
        driver[i].brake = request - braking;
        if (pulse)
            a.throttle = braking ? copysignf(1.f, x[0]) : 0.f;
        // RocketSim reports the actual controller input (including brake
        // pulses), but drives the wheels at full throttle while boost is
        // requested and available. RocketGPU expects that part of the
        // drive input explicitly. Don't override air control or empty boost.
        driver[i].pedal = a.throttle;
        if (a.boost && car.boost > 0.f && car.is_on_ground && !car.is_demoed)
            a.throttle = 1.f;
        out[i] = a;
    }

    __global__ void commands(int n, const uint8_t *reset, const int64_t *seeds, EnvCommand *out)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        EnvCommand cmd{};
        cmd.reset_to_kickoff = reset[i] != 0;
        cmd.reset_tick_count = cmd.reset_scoreboard = reset[i] == 2;
        cmd.keep_boost_pads = reset[i] == 1;
        cmd.kickoff_seed = seeds[i];
        out[i] = cmd;
    }
} // namespace

#define API extern "C" __declspec(dllexport) const char *
API norm_create(Fields **result, const char *directory, int count, int cars,
                uint64_t seed, float *dst, cudaStream_t stream)
{
    return guard([&]
                 {
        ArenaLayout arena;
        arena.mesh_dir = directory;
        arena.planes = ArenaLayout::OfficialPlanes();
        SimConfig cfg;
        cfg.env_count = count;
        cfg.max_cars_per_env = cars;
        cfg.respawn_rng_seed = seed;
        cfg.no_ball_rot = 0;
        auto fields = std::make_unique<Fields>(cfg, arena, seed);
        read_state<<<(count*cars+127)/128,128,0,stream>>>(fields->sim.device_view(),
            count, cars, fields->drivers.ptr, dst, true, nullptr, nullptr);
        check(cudaStreamSynchronize(stream));
        *result = fields.release(); });
}

// Optional separately allocated view keeps the original buffer ABI intact.
API norm_bind_touch_tick(Fields *f, float *touch_tick)
{
    f->touch_tick = touch_tick;
    return nullptr;
}

API norm_bind_events(Fields *f, float *events)
{
    f->events = events;
    return nullptr;
}

static const char *advance(Fields *f, float *dst, const float *inputs, cudaStream_t stream, int start, int end)
{
    return guard([&]
                 {
        int total = f->cars * f->count;
        int blocks = (total+127) / 128;
        for (int t = start; t < end; ++t) {
            drive<<<blocks,128,0,stream>>>(total, f->sim.device_view(), inputs, f->drivers.ptr, f->controls.ptr, t);
            f->sim.step_with_device_controls(f->controls.ptr, 1, total, stream);
        }
        if (end == ticks)
            read_state<<<blocks,128,0,stream>>>(f->sim.device_view(), f->count, f->cars,
                f->drivers.ptr, dst, false, nullptr, f->touch_tick, f->events);
        else
            read_state<true><<<blocks,128,0,stream>>>(f->sim.device_view(), f->count, f->cars,
                f->drivers.ptr, dst, false, nullptr, f->touch_tick, f->events); });
}

API norm_step(Fields *f, float *dst, const float *inputs, cudaStream_t stream)
{
    return advance(f, dst, inputs, stream, 0, ticks);
}

API norm_half_step(Fields *f, float *dst, const float *inputs, int second, cudaStream_t stream)
{
    return advance(f, dst, inputs, stream, second ? ticks / 2 : 0, second ? ticks : ticks / 2);
}

// One host call between rollouts. All supplied poses are fresh grounded
// cars. Public-state upload rebuilds Bullet coordinates and orientation.
API norm_load(Fields *f, float *dst, const float *starts, uint64_t seed, cudaStream_t stream)
{
    return guard([&]
                 {
        int total = f->count * f->cars;
        std::vector<CarState> cars(total);
        std::vector<detail::WheelRuntimeState> wheels(total);
        std::vector<BallState> balls(f->count);
        for (int env = 0; env < f->count; ++env) {
            const float *p = starts + env * (9 + 19 * f->cars);
            pose(balls[env], p);
            p += 9;
            for (int slot = 0; slot < f->cars; ++slot, p += 19) {
                pose(cars[env * f->cars + slot], p);
            }
        }
        // Clear retained contacts, timers, scores, pads and previous inputs.
        // Fresh wheels prevent suspension and jump state from leaking over.
        f->sim.reset_to_kickoff(seed, stream);
        f->sim.upload_car_states(cars.data(), total, stream);
        f->sim.upload_wheel_runtime_states(wheels.data(), total, stream);
        f->sim.upload_ball_states(balls.data(), f->count, stream);
        read_state<<<(total+127)/128,128,0,stream>>>(f->sim.device_view(), f->count, f->cars,
            f->drivers.ptr, dst, true, nullptr, f->touch_tick, f->events);
        // The upload sources above are scoped to this call.
        check(cudaStreamSynchronize(stream)); });
}

API norm_load_device(Fields *f, float *dst, const float *starts, uint64_t seed, cudaStream_t stream)
{
    return guard([&]
                 {
        int total = f->count * f->cars;
        f->sim.reset_to_kickoff(seed, stream);
        auto view = f->sim.device_view();
        const auto &cfg = f->sim.config();
        load_device<<<(total+127)/128,128,0,stream>>>(view, f->count, f->cars, starts);
        // The same two public-state conversions that BatchSim uses for CPU
        // imports. They set Bullet coordinates, basis and ball plane contacts.
        detail::LaunchCanonicalizeImportedCars(detail::CarSpanFromBytes(view.car_states), total, stream, true);
        detail::LaunchCanonicalizeImportedBalls(view.ball_states, f->count,
            const_cast<detail::WorldSolverScratch*>(view.solver_scratch), cfg.mutator, cfg.tick_dt, stream);
        read_state<<<(total+127)/128,128,0,stream>>>(view, f->count, f->cars,
            f->drivers.ptr, dst, true, nullptr, f->touch_tick, f->events); });
}

API norm_reset(Fields *f, float *dst, const uint8_t *reset, const int64_t *seeds, cudaStream_t stream)
{
    return guard([&]
                 {
        commands<<<(f->count+127)/128,128,0,stream>>>(f->count, reset, seeds, f->commands.ptr);
        f->sim.apply_env_commands_device(f->commands.ptr, f->count, stream);
        read_state<<<(f->count*f->cars+127)/128,128,0,stream>>>(f->sim.device_view(),
            f->count, f->cars, f->drivers.ptr, dst, false, reset, f->touch_tick, f->events); });
}

API norm_destroy(Fields *f)
{
    return guard([&]
                 { delete f; });
}
