#include <chrono>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

// PlotJuggler
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "bolt/base/expect.h"
#include "bolt/base/option.h"
#include "bolt/parsers/config.h"

#include "simulation/simulation.h"
#include "simulation/viewer.h"

#include "tgc/twist_gait_positional.h"

namespace {

constexpr double kControlFreq = 200.0;
constexpr double kRenderFreq = 60.0;
constexpr double kRtf = 1.0;           // Real-time factor

bolt::Option<bolt::Vec<6>> v_from_str(bolt::str s)
{
    bolt::Vec<6> V;

    if ((std::stringstream(static_cast<const char*>(s.c_str())) >> V(0) >> V(1) >> V(2) >> V(3) >> V(4) >> V(5)).fail()) {
        return bolt::None;
    }

    return bolt::Some(V);
}

}

int main(int argc, const char* argv[])
{
    bolt::Config config = bolt::expect(bolt::Config::make(argc, argv), "Failed to parse args.");
    const auto& args = config.args();

    bolt::expect(args.size() > 1, "MuJoCo XML not given.");
    bolt::expect(args.size() > 2, "Gait specification YAML not given.");

    // Optional arguments
    double rtf = kRtf;
    if (config.has_key("rtf")) {
        rtf = bolt::expect(config.get_value<double>("rtf"), "Invalid -rtf value");
    }

    double control_freq = kControlFreq;
    if (config.has_key("ctrl_hz")) {
        control_freq = bolt::expect(config.get_value<double>("ctrl_hz"), "Invalid -ctrl_hz value");
    }
    bolt::expect(control_freq > 0.0, "Control frequency must be positive.");

    double render_freq = kRenderFreq;
    if (config.has_key("render_hz")) {
        render_freq = bolt::expect(config.get_value<double>("render_hz"), "Invalid -render_hz value");
    }
    bolt::expect(render_freq > 0.0, "Render frequency must be positive.");

    const double control_dt = 1.0 / control_freq;
    const double render_dt = 1.0 / render_freq;

    bolt::Vec<6> V_cmd = bolt::Vec<6>::Zero();
    if (config.has_key("Vcmd")) {
        V_cmd = bolt::expect(v_from_str(bolt::expect(config.get_value("Vcmd"), "Vcmd missing value")), "Invalid Vcmd.");
    }

    auto simulation = bolt::expect(Simulation::make_shared(args[1]), "Failed to create simulation.");
    auto gait = bolt::expect(tgc::TwistGait_Positional::make(YAML::LoadFile(args[2].c_str())), "Failed to create gait.");
    auto viewer = bolt::expect(Viewer::make_shared(simulation), "Failed to create viewer.");

    double t_prev = 0.0;

    // PlotJuggler UDP
    const int sock = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in plotjuggler_addr{};
    plotjuggler_addr.sin_family = AF_INET;
    plotjuggler_addr.sin_port = htons(9870);
    plotjuggler_addr.sin_addr.s_addr = inet_addr("127.0.0.1");

    std::string json;
    json.reserve(512);

    using Clock = std::chrono::steady_clock;
    const auto render_dt_dur = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(render_dt));

    auto next_render_wall = Clock::now() + render_dt_dur;
    double target_sim_time = simulation->sim_time();
    double next_control_time = target_sim_time;

    while (!viewer->window_should_close()) {
        if (rtf > 0.0) {
            target_sim_time += rtf * render_dt;
        }

        while (true) {
            const double t = simulation->sim_time();

            // Reset simulation
            if (t < t_prev) {
                gait.reset();
                target_sim_time = t + (rtf > 0.0 ? rtf * render_dt : 0.0);
                next_control_time = t;
                next_render_wall = Clock::now() + render_dt_dur;
            }
            t_prev = t;

            if (rtf > 0.0) {
                if (t >= target_sim_time) break;
            } else {
                if (Clock::now() >= next_render_wall) break;
            }

            if (t + 1e-9 >= next_control_time) {
                next_control_time += control_dt;

                // Random twist commands
                if (config.has_key("rand")) {
                    bolt::Vec<6> V_rand = bolt::Vec<6>::Random();
                    bolt::Linear(V_rand) *= 0.8;
                    bolt::Linear(V_rand).z() = 0.0;
                    bolt::Angular(V_rand).x() = 0.0;
                    bolt::Angular(V_rand).y() = 0.0;
                    constexpr double decay = 0.99;
                    V_cmd = decay * V_cmd + (1.0 - decay) * V_rand;
                }

                const bolt::Vec<> q = simulation->joint_pos();
                const bolt::Vec<> tau_ext = simulation->joint_ext_eff();
                const bolt::Vec<3> base_rpy = simulation->base_rpy();
                const bolt::Vec<3> base_ang_vel = simulation->base_ang_vel();

                // Test double swing
                // bolt::Vec<6> V_test = V_cmd;
                // if (t >= 3.0) {
                //     V_test = -V_cmd;
                // }
                // const auto& next_q = gait.next_q(V_test, q, tau_ext, base_rpy, base_ang_vel, control_dt);

                // auto gait_controller_start = std::chrono::high_resolution_clock::now();

                const auto& next_q = gait.next_q(V_cmd, q, tau_ext, base_rpy, base_ang_vel, control_dt);

                // std::chrono::duration<double> gait_controller_duration = std::chrono::high_resolution_clock::now() - gait_controller_start;
                // std::cerr << "gait controller duration: " << gait_controller_duration.count() * 1000000 << " us\n";

                json.clear();
                json += "{\"time\": " + std::to_string(t);
                for (int i = 0; i < gait.n_legs(); ++i) {
                    const auto& f = gait.tip_forces()[i];
                    const double exp_f = gait.exp_tip_forces()[i];
                    const std::string prefix = ", \"L" + std::to_string(i) + "_";
                    json += prefix + "X\": " + std::to_string(f.x());
                    json += prefix + "Y\": " + std::to_string(f.y());
                    json += prefix + "Z\": " + std::to_string(f.z());
                    json += prefix + "exp_Z\": " + std::to_string(exp_f);
                }
                json += "}\n";

                if (sock >= 0) {
                    sendto(sock, json.c_str(), json.length(), 0, reinterpret_cast<const sockaddr*>(&plotjuggler_addr), sizeof(plotjuggler_addr));
                }

                simulation->cmd_pos(next_q);
            }

            simulation->step();
        }

        viewer->update();

        if (rtf > 0.0) {
            const auto now = Clock::now();
            if (next_render_wall > now) {
                std::this_thread::sleep_until(next_render_wall);
            } else {
                // If CPU fell behind
                next_render_wall = now;
            }
            next_render_wall += render_dt_dur;
        } else {
            next_render_wall = Clock::now() + render_dt_dur;
        }
    }

    if (sock >= 0) {
        close(sock);
    }

    return 0;
}