#include <iostream>
#include <iomanip>
#include <utility>
#include <chrono>
#include <thread>

// For plotjuggler
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "bolt/base/option.h"
#include "bolt/base/panic.h"
#include "bolt/base/expect.h"
#include "bolt/parsers/config.h"

#include "simulation/simulation.h"
#include "simulation/viewer.h"

#include "tgc/twist_gait_positional.h"
#include "tgc/index.h"

constexpr double kControlFreq = 200.0; // Control loop frequency (Hz)
constexpr double kRenderFreq = 60.0;   // Render loop frequency (Hz)
constexpr double kRtf = 1.0;           // Real-time factor

// Convert a string to a 6D vector (linear and angular velocity)
bolt::Option<bolt::Vec<6>> VFromStr(bolt::str s) {
    bolt::Vec<6> V;

    if((std::stringstream((const char*)s.c_str()) >> V(0) >> V(1) >> V(2) >> V(3) >> V(4) >> V(5)).fail()) {
        return bolt::None;
    }

    return bolt::Some(V);
}

int main(int argc, const char *argv[])
{
    // Parse command line arguments
    bolt::Config config = bolt::expect(bolt::Config::make(argc, argv), "Failed to parse args.");
    auto& args = config.args();

    bolt::expect(args.size() > 1, "MuJoCo XML file should be specified.");
    bolt::expect(args.size() > 2, "Gait specification YAML file should be specified.");

    double rtf = kRtf;
    if(config.has_key("rtf")) rtf = bolt::expect(config.get_value<double>("rtf"), "Missing or invalid -rtf value");

    // Parse optional control and render frequencies
    double control_freq = kControlFreq;
    if(config.has_key("ctrl_hz")) control_freq = bolt::expect(config.get_value<double>("ctrl_hz"), "Missing or invalid -ctrl_hz value");
    bolt::expect(control_freq > 0.0, "Control frequency must be positive.");

    double render_freq = kRenderFreq;
    if(config.has_key("render_hz")) render_freq = bolt::expect(config.get_value<double>("render_hz"), "Missing or invalid -render_hz value");
    bolt::expect(render_freq > 0.0, "Render frequency must be positive.");

    const double control_dt = 1.0 / control_freq;
    const double render_dt = 1.0 / render_freq;

    // Initialize simulation, gait and viewer
    auto simulation = bolt::expect(Simulation::make_shared(args[1]), "Simulation should have loaded.");

    auto gait = tgc::TwistGait_Positional::make(YAML::LoadFile(args[2].c_str())).get();

    auto viewer = bolt::expect(Viewer::make_shared(simulation), "Viewer should be constructed.");
    
    // Set command velocity
    bolt::Vec<6> V_cmd = bolt::Vec<6>{0,0,0,  0,0,0};
    if(config.has_key("Vcmd")) {
        V_cmd = bolt::expect(VFromStr(bolt::expect(config.get_value("Vcmd"), "Vcmd missing value")), "Invalid Vcmd");
    }
    
    double t_prev = 0.0; // Previous simulation time for reset detection

    // Initilize UDP socket for PlotJuggler
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in plotjuggler_addr;
    plotjuggler_addr.sin_family = AF_INET;
    plotjuggler_addr.sin_port = htons(9870);
    plotjuggler_addr.sin_addr.s_addr = inet_addr("127.0.0.1");

    const int base_id = mj_name2id(&simulation->model(), mjOBJ_BODY, "base");

    // Wall-clock and simulation-time anchors
    using Clock = std::chrono::steady_clock;
    const auto render_dt_dur = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(render_dt));

    auto next_render_wall = Clock::now() + render_dt_dur;
    double target_sim_time = simulation->sim_time();
    double next_control_time = target_sim_time;

    // Simulation loop
    while(!viewer->window_should_close()) {
        if (rtf > 0.0) {
            target_sim_time += rtf * render_dt;
        }

        while (true) {
            double t = simulation->sim_time();

            // Detect reset
            if (t < t_prev) {
                gait.reset();
                target_sim_time = t + (rtf > 0.0 ? rtf * render_dt : 0.0);
                next_control_time = t;
                next_render_wall = Clock::now() + render_dt_dur;
            }
            t_prev = t;

            // Stop stepping when ready to render next frame
            if (rtf > 0.0) {
                if (t >= target_sim_time) break;
            } else {
                if (Clock::now() >= next_render_wall) break;
            }

            // Run twist gait controller at fixed simulation frequency
            if (t + 1e-9 >= next_control_time) {
                next_control_time += control_dt;

                bolt::Vec<> q = simulation->joint_pos();

                // Randomize command velocity
                if (config.has_key("rand")) {
                    bolt::Vec<6> V_rand = bolt::Vec<6>::Random();
                    bolt::Linear(V_rand) *= 8 * 1e-1;
                    bolt::Linear(V_rand).z() = 0.;
                    bolt::Angular(V_rand).x() = 0.;
                    bolt::Angular(V_rand).y() = 0.;
                    double decay = 0.99;
                    V_cmd = decay * V_cmd + (1. - decay) * V_rand;
                }

                // Get joint torques
                bolt::Vec<> tau_ext = simulation->joint_ext_eff();

                // Compute next joint positions
                bolt::Vec<3> base_rpy = simulation->base_rpy();
                bolt::Vec<3> base_ang_vel = simulation->base_ang_vel();

                // // Measure gait controller step duration
                // auto gait_controller_start = std::chrono::high_resolution_clock::now();

                bolt::Vec<> next_q = gait.next_q(V_cmd, q, tau_ext, base_rpy, base_ang_vel, t, control_dt);

                // std::chrono::duration<double> gait_controller_duration = std::chrono::high_resolution_clock::now() - gait_controller_start;
                // std::cerr << "gait controller duration: " << gait_controller_duration.count() * 1000000 << " us\n";

                // Create JSON string for tip forces
                std::string json = "{";
                json += "\"time\": " + std::to_string(t);
                for(int i = 0; i < gait.nLegs(); ++i) {
                    const auto& f = gait.tipForces()[i];
                    const auto& exp_f = gait.expTipForces()[i];
                    std::string prefix = ", \"L" + std::to_string(i) + "_";
                    json += prefix + "X\": " + std::to_string(f.x());
                    json += prefix + "Y\": " + std::to_string(f.y());
                    json += prefix + "Z\": " + std::to_string(f.z());
                    json += prefix + "exp_Z\": " + std::to_string(exp_f);
                }
                json += "}";
                json += "\n";

                // Send tip forces to PlotJuggler via UDP
                sendto(sock, json.c_str(), json.length(), 0, (struct sockaddr *)&plotjuggler_addr, sizeof(plotjuggler_addr));

                // Apply joint commands
                simulation->cmd_pos(next_q);
            }

            // Advance physics by one MuJoCo timestep
            simulation->step();
        }

        // Update viewer once per render frame
        viewer->update();

        // Pace render loop in real time
        if (rtf > 0.0) {
            auto now = Clock::now();
            if (next_render_wall > now) {
                std::this_thread::sleep_until(next_render_wall);
            } else {
                // Prevent catch-up burst if CPU fell behind
                next_render_wall = now;
            }
            next_render_wall += render_dt_dur;
        } else {
            next_render_wall = Clock::now() + render_dt_dur;
        }
    }
}