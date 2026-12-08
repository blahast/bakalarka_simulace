#include "tgc/twist_gait_positional.h"
#include "tgc/parser.h"
#include "tgc/math.h"

#include "tgc/twist_gait.h"
#include "tgc/shaping_functions.h"

#include "bolt/kinematics/screw.h"
#include "bolt/base/option.h"
#include "bolt/eigen/dense.h"
#include "bolt/base/expect.h"
#include "bolt/base/panic.h"
#include "bolt/base/iterator.h"

#include <proxsuite/proxqp/dense/dense.hpp>
#include <pinocchio/parsers/mjcf.hpp>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <algorithm>

#include <cmath>
#include <iostream>
#include <tuple>

namespace tgc {

double a(double t, double T) { return cos(2*M_PI*t/T); }
double A(double t, double T) { return T/2/M_PI*sin(2*M_PI*t/T); }
double int_a(double t1, double t2, double T) { return A(t2, T) - A(t1, T); }

double b(double t, double T) { return M_PI/T*sin(2*M_PI*t/T); }
double B(double t, double T) { return -.5*cos(2*M_PI*t/T); }
double int_b(double t1, double t2, double T) { return B(t2, T) - B(t1, T); }

double c(double t, double T) { return 1 - cos(2*M_PI*t/T); }
// double C(double t, double T) { return t - T/2/M_PI*cos(2*M_PI*t/T); }
// double int_c(double t1, double t2, double T) { return C(t2, T) - C(t1, T); }

inline double BoundedReciprocal(double x, double ub) {
    bolt::expect(x != 0, "Value s/b non-zero.");
    bolt::expect(ub > 0, "Upper bound s/b positive.");
    return std::max(std::min(1/x, ub), -ub);
    // return tanh(ub*x)/abs(x);
}

bolt::Mat<> GaitCorrelations(
    double t_stance,
    double t_swing,
    bolt::VecCRef<> leg_gait_offset);

Eigen::Map<const bolt::Vec<>> EigenFromStd(const std::vector<double>& v);

bolt::Option<double> GammaCosLaw(double a, double b, double c);

std::tuple<double, double, double> Theta_ThetaBound_ThetaBoundMax(
    bolt::VecCRef<6> V,
    bolt::VecCRef<3> tip_position,
    bolt::VecCRef<3> ws_center,
    double ws_r,
    double step_h);

bolt::Option<bolt::SE3<>> TranformFromXYZRPY(const YAML::Node& array6);

bolt::Option<bolt::Vec<>> VectorFromYAML(const YAML::Node& array);

bolt::Option<bolt::KinematicChain> KinematicChainFromYML(const YAML::Node& yml);

template<typename T>
T getOr(bolt::Option<T> opt, T alt) {
    if(opt.is_none()) return alt;
    return opt.get();
}

namespace {

// Strictly parse a required parameter from a YAML node
template<typename T>
T requireParam(const YAML::Node& node, const std::string& key, const std::string& section_path) {
    if (!node || !node.IsMap() || !node[key].IsDefined() || node[key].IsNull()) {
        throw std::runtime_error("Missing required parameter '" + section_path + "." + key + "' in configuration.");
    }
    try {
        return node[key].as<T>();
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("Invalid data type for parameter '" + section_path + "." + key + "': " + e.what());
    }
}

// Retrieve a required subsection from a parent YAML node
YAML::Node requireSection(const YAML::Node& parent, const std::string& key, const std::string& parent_path = "root") {
    std::string full_path = (parent_path == "root") ? key : (parent_path + "." + key);
    if (!parent || !parent.IsMap() || !parent[key].IsDefined() || parent[key].IsNull()) {
        throw std::runtime_error("Missing required section '" + full_path + "' in configuration.");
    }
    return parent[key];
}

} // namespace

/* static */
bolt::Option<TwistGait_Positional> TwistGait_Positional::make(const YAML::Node& yml_data)
{
    try {
        if (!yml_data.IsDefined() || !yml_data.IsMap()) {
            std::cerr << "[TwistGait_Positional::make] Config error: Root YAML node is undefined or not a map." << std::endl;
            return bolt::None;
        }

        // Leg template
        auto leg_tmpl_yml   = requireSection(yml_data, "leg_tmpl");
        auto names_yml      = requireSection(leg_tmpl_yml, "names", "leg_tmpl");
        auto transforms_yml = requireSection(leg_tmpl_yml, "transforms", "leg_tmpl");
        auto nominal_yml    = requireSection(leg_tmpl_yml, "nominal", "leg_tmpl");

        if (!names_yml.IsSequence() || !transforms_yml.IsSequence() || !nominal_yml.IsSequence() ||
            names_yml.size() + 1 != transforms_yml.size() || names_yml.size() != nominal_yml.size()) {
            throw std::runtime_error("Inconsistent dimensions of 'names', 'transforms', and 'nominal' in 'leg_tmpl'.");
        }

        auto leg_model_opt = KinematicChainFromYML(transforms_yml);
        if (leg_model_opt.is_none()) {
            throw std::runtime_error("Failed to build kinematic chain from 'leg_tmpl.transforms'.");
        }
        auto leg_model = leg_model_opt.get();

        auto nominal_opt = VectorFromYAML(nominal_yml);
        if (nominal_opt.is_none()) {
            throw std::runtime_error("Failed to parse vector 'leg_tmpl.nominal'.");
        }
        bolt::Vec<> nominal_leg_q = (M_PI / 180.0) * nominal_opt.get();

        double wsr       = requireParam<double>(leg_tmpl_yml, "ws_radius", "leg_tmpl");
        double leg_z_min = requireParam<double>(leg_tmpl_yml, "leg_z_min", "leg_tmpl");
        double leg_z_max = requireParam<double>(leg_tmpl_yml, "leg_z_max", "leg_tmpl");
        if (leg_z_min >= leg_z_max) {
            throw std::runtime_error("'leg_tmpl.leg_z_min' must be strictly less than 'leg_tmpl.leg_z_max'.");
        }

        // Joint names
        std::vector<std::string> leg_joint_names;
        for (const auto& jn : names_yml) {
            leg_joint_names.push_back(jn.as<std::string>());
        }

        // Gait parameters
        auto gait_yml     = requireSection(yml_data, "gait");
        double t_stance   = requireParam<double>(gait_yml, "stance", "gait");
        double t_swing    = requireParam<double>(gait_yml, "swing", "gait");
        double step_h     = requireParam<double>(gait_yml, "step_height", "gait");
        double search_vel = requireParam<double>(gait_yml, "search_vel", "gait");

        // Legs
        auto legs_yml = requireSection(yml_data, "legs");
        if (!legs_yml.IsSequence() || legs_yml.size() == 0) {
            throw std::runtime_error("Section 'legs' must be a non-empty sequence.");
        }

        std::vector<bolt::Unaligned_t<bolt::SE3<>>> leg_Tb;
        std::vector<std::string> leg_names;
        std::vector<double> leg_gait_offset;

        // Parse leg base transforms, names, and gait offsets
        for (size_t idx = 0; idx < legs_yml.size(); ++idx) {
            std::string path = "legs[" + std::to_string(idx) + "]";
            const auto& leg = legs_yml[idx];

            auto base_yml = requireSection(leg, "base", path);
            auto base_T_opt = TranformFromXYZRPY(base_yml);
            if (base_T_opt.is_none()) {
                throw std::runtime_error("Invalid transform in '" + path + ".base'.");
            }
            leg_Tb.emplace_back(base_T_opt.get());
            leg_names.push_back(requireParam<std::string>(leg, "name", path));
            leg_gait_offset.push_back(requireParam<double>(leg, "offset", path));
        }

        // Admittance and subsections
        auto adm_yml                            = requireSection(yml_data, "admittance");
        auto stance_yml                         = requireSection(adm_yml, "stance", "admittance");
        auto swing_yml                          = requireSection(adm_yml, "swing", "admittance");
        auto weight_yml                         = requireSection(adm_yml, "weight_compensation", "admittance");
        auto com_yml                            = requireSection(adm_yml, "com_compensation", "admittance");
        auto tilt_yml                           = requireSection(adm_yml, "tilt_control", "admittance");
        auto terrain_yml                        = requireSection(adm_yml, "terrain_adaptation", "admittance");
        auto height_yml                         = requireSection(adm_yml, "height_control", "admittance");

        // General admittance
        bool   adm_enable                       = requireParam<bool>(adm_yml, "enable", "admittance");
        double adm_force_touchdown_threshold    = requireParam<double>(adm_yml, "force_touchdown_threshold", "admittance");
        double force_ema                        = requireParam<double>(adm_yml, "force_ema", "admittance");

        // Stance admittance
        double stance_adm_stiffness             = requireParam<double>(stance_yml, "virtual_stiffness", "admittance.stance");
        double stance_damping_ratio             = requireParam<double>(stance_yml, "virtual_damping_ratio", "admittance.stance");
        double stance_adm_mass                  = requireParam<double>(stance_yml, "virtual_mass", "admittance.stance");
        double stance_adm_damping               = stance_damping_ratio * 2.0 * std::sqrt(stance_adm_stiffness * stance_adm_mass);

        // Swing admittance
        double swing_adm_stiffness              = requireParam<double>(swing_yml, "virtual_stiffness", "admittance.swing");
        double swing_damping_ratio              = requireParam<double>(swing_yml, "virtual_damping_ratio", "admittance.swing");
        double swing_adm_mass                   = requireParam<double>(swing_yml, "virtual_mass", "admittance.swing");
        double swing_adm_damping                = swing_damping_ratio * 2.0 * std::sqrt(swing_adm_stiffness * swing_adm_mass);

        // Weight compensation
        bool   adm_robot_weight_compensation    = requireParam<bool>(weight_yml, "enable", "admittance.weight_compensation");
        double adm_robot_mass                   = requireParam<double>(weight_yml, "robot_mass", "admittance.weight_compensation");
        double expected_force_multiplier        = requireParam<double>(weight_yml, "expected_force_multiplier", "admittance.weight_compensation");
        double alpha                            = requireParam<double>(weight_yml, "alpha", "admittance.weight_compensation");
        double beta                             = requireParam<double>(weight_yml, "beta", "admittance.weight_compensation");
        double weight_ramp_time_load            = requireParam<double>(weight_yml, "weight_ramp_time_load", "admittance.weight_compensation");
        double weight_ramp_time_unload          = requireParam<double>(weight_yml, "weight_ramp_time_unload", "admittance.weight_compensation");

        // CoM compensation
        bool        CoM_compensation            = requireParam<bool>(com_yml, "enable", "admittance.com_compensation");
        std::string robot_xml                   = requireParam<std::string>(com_yml, "robot_xml", "admittance.com_compensation");

        // Tilt control
        bool   posture_stabilization            = requireParam<bool>(tilt_yml, "enable", "admittance.tilt_control");
        double tilt_kp                          = requireParam<double>(tilt_yml, "kp", "admittance.tilt_control");
        double tilt_ki                          = requireParam<double>(tilt_yml, "ki", "admittance.tilt_control");
        double tilt_kd                          = requireParam<double>(tilt_yml, "kd", "admittance.tilt_control");
        double tilt_max_torque                  = requireParam<double>(tilt_yml, "max_torque", "admittance.tilt_control");

        // Terrain adaptation
        bool   terrain_adaptation               = requireParam<bool>(terrain_yml, "enable", "admittance.terrain_adaptation");
        double terrain_plane_ema                = requireParam<double>(terrain_yml, "plane_ema", "admittance.terrain_adaptation");
        double terrain_max_tilt                 = requireParam<double>(terrain_yml, "max_tilt_deg", "admittance.terrain_adaptation") * (M_PI / 180.0);

        // Height control
        bool   height_control                   = requireParam<bool>(height_yml, "enable", "admittance.height_control");
        double height_kp                        = requireParam<double>(height_yml, "kp", "admittance.height_control");
        double height_ki                        = requireParam<double>(height_yml, "ki", "admittance.height_control");
        double height_max_offset                = requireParam<double>(height_yml, "max_offset", "admittance.height_control");

        // Initialize Pinocchio model
        pinocchio::Model pin_model;
        pinocchio::Data pin_data;
        std::vector<int> q_to_pin_idx;
        Eigen::VectorXd q_pin;
        bool pin_initialized = false;

        // Load Pinocchio model
        if (adm_enable && adm_robot_weight_compensation && CoM_compensation) {
            if (robot_xml.empty()) {
                throw std::runtime_error("'admittance.com_compensation.robot_xml' is empty.");
            }
            pinocchio::mjcf::buildModel(robot_xml, pin_model);
            pin_data = pinocchio::Data(pin_model);
            q_pin = pinocchio::neutral(pin_model);

            // Build joint name mapping
            for (const auto& ln : leg_names) {
                for (const auto& jn : leg_joint_names) {
                    std::string full_name = jn + "_" + ln;
                    if (pin_model.existJointName(full_name)) {
                        pinocchio::JointIndex jid = pin_model.getJointId(full_name);
                        q_to_pin_idx.push_back(pin_model.joints[jid].idx_q());
                    } else {
                        throw std::runtime_error("Joint '" + full_name + "' not found in Pinocchio model '" + robot_xml + "'.");
                    }
                }
            }
            pin_initialized = true;
        }

        // Gait correlations
        bolt::Mat<> C = GaitCorrelations(t_stance, t_swing, EigenFromStd(leg_gait_offset));

        // Compute nominal leg tip positions (robot base frame)
        std::vector<bolt::SE3<>> T0;
        double nominal_z_sum = 0.0;
        for (size_t i = 0; i < leg_Tb.size(); ++i) {
            T0.emplace_back(leg_Tb[i] * leg_model.FK(nominal_leg_q));
            nominal_z_sum += T0.back().translation().z();
        }
        double nominal_height = -nominal_z_sum / static_cast<double>(T0.size());

        // Create gait controller
        auto gait_res = TwistGait::make(
            StrideCos(),
            LiftSin(),
            GainCos(),
            C,
            t_swing,
            step_h,
            wsr,
            T0,
            adm_enable,
            search_vel,
            leg_z_min
        );

        // Check if gait controller was successfully created
        if (gait_res.is_err()) {
            throw std::runtime_error("Failed to initialize internal TwistGait controller.");
        }

        return bolt::Some(TwistGait_Positional(
            leg_model,
            leg_names,
            leg_joint_names,
            leg_Tb,
            nominal_leg_q,
            wsr,
            leg_z_min,
            leg_z_max,
            step_h,
            t_stance,
            t_swing,
            EigenFromStd(leg_gait_offset).matrix(),
            C,
            gait_res.get(),
            adm_enable,
            stance_adm_stiffness,
            stance_adm_damping,
            stance_adm_mass,
            swing_adm_stiffness,
            swing_adm_damping,
            swing_adm_mass,
            force_ema,
            adm_force_touchdown_threshold,
            adm_robot_weight_compensation,
            adm_robot_mass,
            expected_force_multiplier,
            alpha,
            beta,
            weight_ramp_time_load,
            weight_ramp_time_unload,
            CoM_compensation,
            posture_stabilization,
            tilt_kp,
            tilt_ki,
            tilt_kd,
            tilt_max_torque,
            terrain_adaptation,
            terrain_plane_ema,
            terrain_max_tilt,
            height_control,
            height_kp,
            height_ki,
            height_max_offset,
            nominal_height,
            pin_model,
            pin_data,
            q_to_pin_idx,
            q_pin,
            pin_initialized
        ));

    } catch (const std::exception& e) {
        std::cerr << "[TwistGait_Positional::make] Configuration error: " << e.what() << std::endl;
        return bolt::None;
    }
}

void TwistGait_Positional::reset()
{
    _.gait.reset();
    _.q = nominal_q();

    // Initialize admittance states to zero
    _.adm_pos_z.assign(nLegs(), 0.0);
    _.adm_vel_z.assign(nLegs(), 0.0);

    // Initialize tip forces to zero
    _.tip_forces.assign(nLegs(), bolt::Vec<3>::Zero());

    // Initialize expected forces to zero
    _.expected_fz.assign(nLegs(), 0.0);
    
    // Initialize contact state vector
    _.touchdown_detected.assign(nLegs(), true);

    // Initialize QP solver
    _.qp.reset();

    // Initialize force vectors
    _.f_max.assign(nLegs(), 0.0);
    _.f_qp.assign(nLegs(), 0.0);

    // Initialize posture control integrated errors
    _.roll_int = 0.0;
    _.pitch_int = 0.0;

    // Initialize terrain estimation and height control states
    _.terrain_roll = 0.0;
    _.terrain_pitch = 0.0;
    _.current_height = _.nominal_height;
    _.height_int = 0.0;
}

void TwistGait_Positional::printLegs() const
{
    for(auto ln : _.leg_names) {
        std::cout << ln << std::endl;
        for(auto jn : _.leg_joint_names) {
            std::cout << '\t' << jn << "_" << ln << std::endl;
        }
    }
}

std::vector<std::string> TwistGait_Positional::jointNames() const
{
    std::vector<std::string> names;
    for(auto ln : _.leg_names) {
        for(auto jn : _.leg_joint_names) {
            names.push_back(jn + "_" + ln);
        }
    }
    return names;
}

bolt::Vec<> TwistGait_Positional::nominal_q() const
{
    bolt::Vec<> q(nDof());
    for(int i = 0; i < q.size(); i+=_.leg_model.nDof()) {
        q.segment(i, _.leg_model.nDof()) = _.nominal_leg_q;
    }
    return q;
}

bolt::Vec<> TwistGait_Positional::next_q(
    bolt::VecCRef<6> V,
    bolt::VecCRef<> q,
    bolt::VecCRef<> tau,
    bolt::VecCRef<3> base_rpy,
    bolt::VecCRef<3> base_ang_vel,
    double t,
    double dt)
{
    bolt::expect(bolt::Linear(V).z() == 0. && bolt::Angular(V).x() == 0. && bolt::Angular(V).y() == 0., "Command velocity should be planar.");

    // Robot weight
    const double F_g = _.adm_robot_mass * 9.81; 
    const double f_cap = 0.5 * F_g;

    std::vector<bolt::Vec<3>> measured_forces(nLegs(), bolt::Vec<3>::Zero());

    double height_offset_z = 0.0;

    if (_.adm_enable) {
        // Measure forces and manage contact state for all legs
        for(int i = 0; i < nLegs(); ++i) {
            auto tau_i = tau.segment(i * _.leg_model.nDof(), _.leg_model.nDof());
            
            bolt::Vec<3> raw_force = compute_measured_force(i, tau_i, _.leg_Tb[i], q);
            measured_forces[i] = raw_force;
            
            // Symetrical low pass filter for measured XY forces
            const double alpha_xy = _.force_ema;
            measured_forces[i].x() = alpha_xy * raw_force.x() + (1.0 - alpha_xy) * _.tip_forces[i].x();
            measured_forces[i].y() = alpha_xy * raw_force.y() + (1.0 - alpha_xy) * _.tip_forces[i].y();

            // Asymetrical low pass filter for measured Z forces
            const double alpha_rise = _.force_ema;
            const double alpha_fall = 1.0;
            
            if (raw_force.z() > _.tip_forces[i].z()) {
                measured_forces[i].z() = alpha_rise * raw_force.z() + (1.0 - alpha_rise) * _.tip_forces[i].z();
            } else {
                measured_forces[i].z() = alpha_fall * raw_force.z() + (1.0 - alpha_fall) * _.tip_forces[i].z();
            }
            
            _.tip_forces[i] = measured_forces[i];

            if (_.gait.is_stance(i) || _.gait.is_searching(i)) {
                // First stance or search contact
                if (!_.touchdown_detected[i] && measured_forces[i].z() > _.adm_force_touchdown_threshold) {
                    _.touchdown_detected[i] = true;
                }
            } else {
                // Swing
                auto phase_opt = _.gait.phase(i);

                if (phase_opt.is_none() || phase_opt.get() <= 0.5) {
                    _.touchdown_detected[i] = false;
                } else if (!_.touchdown_detected[i] && measured_forces[i].z() > _.adm_force_touchdown_threshold) {
                    _.touchdown_detected[i] = true;
                }
            }
        }

        // Update force and admittance ramp
        for(int i = 0; i < nLegs(); ++i) {
            const double target = (_.gait.is_stance(i) || _.touchdown_detected[i]) ? f_cap : 0.0;
            const double ramp_time = (target < _.f_max[i]) ? _.weight_ramp_time_unload : _.weight_ramp_time_load;
            const double rate = (ramp_time > 0.0) ? f_cap / ramp_time : 1e9;

            // Ramp f_max towards target
            if (target < _.f_max[i]) {
                if (_.adm_robot_weight_compensation) {
                    _.f_max[i] = std::min(_.f_max[i], _.f_qp[i]);
                }
                _.f_max[i] = std::max(target, _.f_max[i] - rate * dt);
            } else {
                _.f_max[i] = std::min(target, _.f_max[i] + rate * dt);
            }
        }

        // Rotation from base frame to global frame
        Eigen::Matrix3d R_hb = (Eigen::AngleAxisd(base_rpy.y(), Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(base_rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();

        // Estimate terrain plane and body height from stance leg positions
        if (_.terrain_adaptation || _.height_control) {
            estimate_terrain_plane(R_hb, q);
        }

        // Positional body height controller (PI)
        if (_.height_control) {
            const double height_err = _.nominal_height - _.current_height;

            if (_.height_ki > 1e-6) {
                const double max_int = _.height_max_offset / _.height_ki;
                _.height_int = std::clamp(_.height_int + height_err * dt, -max_int, max_int);
            }

            // Positive height_err (body too low) requires pushing feet down (negative Z in base frame)
            height_offset_z = std::clamp(-(_.height_kp * height_err + _.height_ki * _.height_int), -_.height_max_offset, _.height_max_offset);
        }

        if (_.adm_robot_weight_compensation) {
            // Compute CoM in robot base frame using Pinocchio
            Eigen::Vector3d com = Eigen::Vector3d::Zero();
            if (_.CoM_compensation && _.pin_initialized) {
                for (int i = 0; i < q.size(); ++i) {
                    if (_.q_to_pin_idx[i] >= 0) {
                        _.q_pin[_.q_to_pin_idx[i]] = q[i];
                    }
                }
                com = pinocchio::centerOfMass(_.pin_model, _.pin_data, _.q_pin); // Compute CoM in world frame
                com = _.pin_data.oMi[1].actInv(com); // Transform CoM to base frame
            }

            // Roll/pitch stabilization torque
            double tau_roll = 0.0;
            double tau_pitch = 0.0;
            if (_.posture_stabilization) {
                const double target_roll  = _.terrain_adaptation ? _.terrain_roll  : 0.0;
                const double target_pitch = _.terrain_adaptation ? _.terrain_pitch : 0.0;
                const double roll_err  = base_rpy.x() - target_roll;
                const double pitch_err = base_rpy.y() - target_pitch;
                const double wx        = base_ang_vel.x();
                const double wy        = base_ang_vel.y();

                // Integrate roll and pitch with anti-windup
                if (_.tilt_ki > 1e-6) {
                    const double max_int = _.tilt_max_torque / _.tilt_ki;
                    _.roll_int  = std::clamp(_.roll_int  + roll_err  * dt, -max_int, max_int);
                    _.pitch_int = std::clamp(_.pitch_int + pitch_err * dt, -max_int, max_int);
                }

                // Compute roll and pitch torques with PID
                tau_roll  = std::clamp(-(_.tilt_kp * roll_err  + _.tilt_ki * _.roll_int  + _.tilt_kd * wx), -_.tilt_max_torque, _.tilt_max_torque);
                tau_pitch = std::clamp(-(_.tilt_kp * pitch_err + _.tilt_ki * _.pitch_int + _.tilt_kd * wy), -_.tilt_max_torque, _.tilt_max_torque);
            }

            // Weight distribution using QP solver
            bool any_cap = std::any_of(_.f_max.begin(), _.f_max.end(), [](double f){ return f > 0.0; });
            _.f_qp.assign(nLegs(), 0.0);
            if (any_cap) {
                _.f_qp = distribute_weight(_.f_max, F_g, com, R_hb, q, tau_roll, tau_pitch);
            }

            // Expected forces for based on stance and weight distribution
            for(int i = 0; i < nLegs(); ++i) {
                _.expected_fz[i] = _.expected_force_multiplier * R_hb(2, 2) * _.f_qp[i];
            }
        } else {
            _.expected_fz.assign(nLegs(), 0.0);
        }
    } else {
        _.touchdown_detected.assign(nLegs(), false);
    }

    // Split q into segments
    std::vector<bolt::MatRef<>> ql;
    for(int i = 0; i < nLegs(); ++i) {
        ql.emplace_back(_.q.segment(i * _.leg_model.nDof(), _.leg_model.nDof()));
    }

    // Apply posture control, admittance control, Z clamping
    int i = 0;
    for(auto[Tt, qli, Tb] : bolt::Zip(_.gait.T_tip(), ql, _.leg_Tb)) {
        bolt::Vec<3> p_adj = Tt.translation();

        if (_.adm_enable) {
            double ratio = (f_cap > 1e-6) ? (_.f_max[i] / f_cap) : 0.0;
            
            double current_stiffness = _.swing_adm_stiffness + ratio * (_.stance_adm_stiffness - _.swing_adm_stiffness);
            double current_damping   = _.swing_adm_damping + ratio * (_.stance_adm_damping - _.swing_adm_damping);
            double current_mass      = _.swing_adm_mass + ratio * (_.stance_adm_mass - _.swing_adm_mass);

            bolt::Vec<3> p_rot = Tt.translation();

            // Admittance Z offset
            double z_offset = apply_admittance(current_stiffness, current_damping, current_mass, measured_forces[i], _.expected_fz[i], dt, i);

            // Combine and clamp Z position
            double z_unclamped = p_rot.z() + z_offset + height_offset_z;
            double z_clamped = std::clamp(z_unclamped, _.leg_z_min, _.leg_z_max);
            p_adj.z() = z_clamped;

            // Anti-windup for admittance
            if (z_clamped != z_unclamped) {
                _.adm_pos_z[i] = z_clamped - p_rot.z() - height_offset_z;
                if ((z_clamped >= _.leg_z_max && _.adm_vel_z[i] > 0.0) ||
                    (z_clamped <= _.leg_z_min && _.adm_vel_z[i] < 0.0)) {
                    _.adm_vel_z[i] = 0.0;
                }
            }
        }

        bolt::SE3<> T_adj = Tt;
        T_adj.translation() = p_adj;
        
        qli = bolt::expect(_.leg_model.IK((Tb.inverse() * T_adj).translation(), qli), "IK failure.");
        i++;
    }

    std::vector<bool> is_loaded(nLegs(), false);
    for(int i = 0; i < nLegs(); ++i) {
        is_loaded[i] = _.touchdown_detected[i] && (_.f_max[i] >= 0.7 * f_cap);
    }

    _.gait.step(V, dt, _.touchdown_detected, is_loaded);

    return _.q;
}

void TwistGait_Positional::estimate_terrain_plane(const Eigen::Matrix3d& R_hb, bolt::VecCRef<> q)
{
    const int n = nLegs();
    const int dof_per_leg = _.leg_model.nDof();

    std::vector<Eigen::Vector3d> contact_pts_h;
    contact_pts_h.reserve(n);

    for (int i = 0; i < n; ++i) {
        if (_.touchdown_detected[i]) {
            bolt::Vec<> q_leg = q.segment(i * dof_per_leg, dof_per_leg);
            Eigen::Vector3d p_b = (_.leg_Tb[i] * _.leg_model.FK(q_leg)).translation();
            contact_pts_h.push_back(R_hb * p_b);
        }
    }

    // At least 3 contact points to define a plane
    if (contact_pts_h.size() < 3) {
        return;
    }

    const int m = static_cast<int>(contact_pts_h.size());
    Eigen::MatrixXd A(m, 3);
    Eigen::VectorXd z(m);

    for (int i = 0; i < m; ++i) {
        A(i, 0) = contact_pts_h[i].x();
        A(i, 1) = contact_pts_h[i].y();
        A(i, 2) = 1.0;
        z(i)    = contact_pts_h[i].z();
    }

    // Least-squares for plane z = a*x + b*y + c
    Eigen::Vector3d coeffs = A.colPivHouseholderQr().solve(z);
    const double a = coeffs(0);
    const double b = coeffs(1);
    const double c = coeffs(2);

    // Upward unit normal in gravity-aligned frame
    Eigen::Vector3d n_h(-a, -b, 1.0);
    n_h.normalize();

    // Target roll and pitch to align body Z-axis with terrain normal
    double raw_roll  = std::asin(std::clamp(-n_h.y(), -1.0, 1.0));
    double raw_pitch = std::atan2(n_h.x(), n_h.z());

    raw_roll  = std::clamp(raw_roll,  -_.terrain_max_tilt, _.terrain_max_tilt);
    raw_pitch = std::clamp(raw_pitch, -_.terrain_max_tilt, _.terrain_max_tilt);

    // Distance from body origin to terrain plane
    double raw_height = -c * n_h.z();

    // EMA filter
    const double alpha = _.terrain_plane_ema;
    _.terrain_roll   = alpha * raw_roll   + (1.0 - alpha) * _.terrain_roll;
    _.terrain_pitch  = alpha * raw_pitch  + (1.0 - alpha) * _.terrain_pitch;
    _.current_height = alpha * raw_height + (1.0 - alpha) * _.current_height;
}

std::vector<double> TwistGait_Positional::distribute_weight(
    const std::vector<double>& f_max,
    double F_g,
    const Eigen::Vector3d& com,
    const Eigen::Matrix3d& R_hb,
    bolt::VecCRef<> q,
    double tau_roll,
    double tau_pitch)
{
    const int n = nLegs();
    const int dof_per_leg = _.leg_model.nDof();

    // Rotate CoM to gravity aligned frame
    Eigen::Vector3d com_h = R_hb * com;

    Eigen::MatrixXd A(3, n);
    for(int i = 0; i < n; ++i) {
        bolt::Vec<> q_leg = q.segment(i * dof_per_leg, dof_per_leg);
        bolt::Vec<3> p_b = (_.leg_Tb[i] * _.leg_model.FK(q_leg)).translation();
        Eigen::Vector3d p_h = R_hb * p_b;
        A(0, i) = 1.0;
        A(1, i) = p_h.y();
        A(2, i) = p_h.x();
    }

    // Eigen::Vector3d B(F_g, F_g * com_h.y(), F_g * com_h.x());
    Eigen::Vector3d B(F_g, F_g * com_h.y() + tau_roll, F_g * com_h.x() - tau_pitch);
    Eigen::Vector3d Q(1.0, _.beta, _.beta);

    Eigen::MatrixXd H = A.transpose() * Q.asDiagonal() * A + _.alpha * Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd g = -A.transpose() * Q.cwiseProduct(B);

    Eigen::MatrixXd C = Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd l = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd u = Eigen::Map<const Eigen::VectorXd>(f_max.data(), n);

    if(!_.qp) {
        _.qp.emplace(n, 0, n);
        _.qp->settings.eps_abs = 1e-6;
        _.qp->settings.eps_rel = 0.0;
        _.qp->settings.max_iter = 50;
        _.qp->settings.initial_guess = proxsuite::proxqp::InitialGuessStatus::WARM_START;
        _.qp->init(H, g, proxsuite::nullopt, proxsuite::nullopt, C, l, u);
        _.qp->solve();
    } else {
        Eigen::VectorXd x_prev = _.qp->results.x;
        _.qp->update(H, g, proxsuite::nullopt, proxsuite::nullopt, proxsuite::nullopt, proxsuite::nullopt, u, false);
        _.qp->solve(x_prev, proxsuite::nullopt, proxsuite::nullopt);
    }

    std::vector<double> f(n, 0.0);
    if(_.qp->results.info.status == proxsuite::proxqp::QPSolverOutput::PROXQP_SOLVED) {
        for(int i = 0; i < n; ++i) {
            f[i] = std::clamp(_.qp->results.x(i), 0.0, f_max[i]);
        }
    } else {
        // Fallback
        int k = 0;
        for(int i = 0; i < n; ++i) if(f_max[i] > 0.0) ++k;
        for(int i = 0; i < n; ++i) if(f_max[i] > 0.0) f[i] = std::min(F_g / k, f_max[i]);
        std::cerr << "Weight QP not solved, using uniform fallback." << std::endl;
    }
    return f;
}

double TwistGait_Positional::apply_admittance(
    const double adm_stiffness,
    const double adm_damping,
    const double adm_mass,
    bolt::VecCRef<3> measured_force,
    double expected_fz, 
    double dt, 
    int i)                    
{

    // Divide by zero and enable check
    if (adm_mass <= 1e-6 || !_.adm_enable) {
        return 0.0;
    }

    // Isolate dynamic force
    double measured_fz = measured_force.z();
    double delta_f_z = _.adm_robot_weight_compensation ? measured_fz - expected_fz : measured_fz;

    //------------------------------------------------------------------------

    // Semi-implicit Euler integration
    // Calculate z-axis acceleration
    double a_z = (delta_f_z - adm_damping * _.adm_vel_z[i] - adm_stiffness * _.adm_pos_z[i]) / adm_mass;

    // Integrate acceleration to get velocity and position (semi-implicit euler)
    _.adm_vel_z[i] += a_z * dt;
    _.adm_pos_z[i] += _.adm_vel_z[i] * dt;

    //------------------------------------------------------------------------

    // // Runge-Kutta 4th order integration
    // auto calc_accel = [&](double pos, double vel) {
    //     return (delta_f_z - adm_damping * vel - adm_stiffness * pos) / adm_mass;
    // };

    // double p0 = _.adm_pos_z[i];
    // double v0 = _.adm_vel_z[i];

    // double k1_v = calc_accel(p0, v0);
    // double k1_p = v0;

    // double k2_v = calc_accel(p0 + 0.5 * dt * k1_p, v0 + 0.5 * dt * k1_v);
    // double k2_p = v0 + 0.5 * dt * k1_v;

    // double k3_v = calc_accel(p0 + 0.5 * dt * k2_p, v0 + 0.5 * dt * k2_v);
    // double k3_p = v0 + 0.5 * dt * k2_v;

    // double k4_v = calc_accel(p0 + dt * k3_p, v0 + dt * k3_v);
    // double k4_p = v0 + dt * k3_v;

    // // Integrate acceleration to get velocity and position (RK4)
    // _.adm_vel_z[i] += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
    // _.adm_pos_z[i] += (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);

    //------------------------------------------------------------------------

    return _.adm_pos_z[i];
}

// Calculate tip force from joint torques
bolt::Vec<3> TwistGait_Positional::compute_measured_force(int i, bolt::VecCRef<> tau_ext_leg, const bolt::SE3<>& Tb, bolt::VecCRef<> q) {
    // Deadband to compensate for friction loss
    bolt::Vec<> tau_active = tau_ext_leg.unaryExpr([](double tau) {
        const double friction_loss = 0.03;
        if (tau > friction_loss) return tau - friction_loss;
        if (tau < -friction_loss) return tau + friction_loss;
        return 0.0;
    });

    int dof_per_leg = _.leg_model.nDof();
    bolt::Vec<> q_leg = q.segment(i * dof_per_leg, dof_per_leg);

    // Compute the Jacobian and the tip transform
    bolt::SE3<double> T = _.leg_model.FK(q_leg);
    bolt::Mat<6, -1, double> jac = _.leg_model.J(q_leg);
    bolt::Mat<3, -1, double> jac_linear = jac.bottomRows<3>() + jac.topRows<3>().colwise().cross(T.translation());

    // Compute the tip force in the base frame
    bolt::Vec<3> tip_force_local = jac_linear.transpose().completeOrthogonalDecomposition().solve(tau_active);
    return Tb.rotation() * tip_force_local;
}

bolt::Mat<> GaitCorrelations(double t_stance, double t_swing, bolt::VecCRef<> leg_gait_offset)
{
    int n = leg_gait_offset.size();

    bolt::Mat<> C(n, n);
    for(int i = 0; i < n; ++i) {
        for(int j = 0; j <= i; ++j) {
            double offset = std::abs(leg_gait_offset[i] - leg_gait_offset[j]);
            if(offset >= t_swing) offset = std::abs(offset - t_stance - t_swing);
            C(i,j) = C(j,i) = offset < t_swing ? 1 - 2*offset/t_swing : -1;
        }
    }

    return C;
}

Eigen::Map<const bolt::Vec<>> EigenFromStd(const std::vector<double>& v)
{
    return Eigen::Map<const bolt::Vec<>>(v.data(), v.size());
}

bolt::Option<double> GammaCosLaw(double a, double b, double c)
{
    double cg = (a*a + b*b - c*c)/2/a/b;
    if (std::abs(cg) > 1) return bolt::None;
    return bolt::Some(std::acos(cg));
}

std::tuple<double, double, double> Theta_ThetaBound_ThetaBoundMax(
    bolt::VecCRef<6> V,
    bolt::VecCRef<3> tip_position,
    bolt::VecCRef<3> ws_center,
    double ws_r,
    double step_h)
{
    bolt::Vec<3> d = ws_center - tip_position;
    d.z() = 0;
    double theta, theta_bound, theta_bound_max;
    if(V.isZero(0)) {
        theta = d.norm();
        theta_bound = 1;
        theta_bound_max = 1;
    } else if(bolt::Angular(V).isZero(0)) {
        bolt::Vec<3> vn = bolt::Linear(V).normalized();
        double v_norm = bolt::Linear(V).norm();

        theta = d.dot(vn)/v_norm;
        theta_bound = sqrt(ws_r*ws_r - d.cross(vn).squaredNorm())/v_norm;
        theta_bound_max = ws_r/v_norm;
    } else {
        bolt::Vec<3> v_c = bolt::Linear(V) - ws_center.cross(bolt::Angular(V));
        bolt::Vec<3> v_t = bolt::Linear(V) - tip_position.cross(bolt::Angular(V));
        double v_c_n = v_c.norm();
        double v_t_n = v_t.norm();
        double w = abs(bolt::Angular(V).z());

        theta = copysign(
            acos_abxx(
                v_c_n/v_t_n/2 + v_t_n/v_c_n/2,
                d.squaredNorm()/v_c_n/v_t_n/2,
                w
            )/w,
            v_c.dot(d)
        );
        theta_bound = acos_abxx(
            v_c_n/v_t_n/2 + v_t_n/v_c_n/2,
            (ws_r/v_c_n)*(ws_r/v_t_n)/2,
            w
        )/w;
        theta_bound_max = acos_abxx(1, pow(ws_r/v_c_n, 2)/2, w)/w;
    } 
    return {theta, theta_bound, theta_bound_max};
}

bolt::Option<bolt::SE3<>> TranformFromXYZRPY(const YAML::Node& array6)
{
    if(!array6.IsSequence() || array6.size() != 6) return bolt::None;

    try{
        return bolt::Some(bolt::SE3<>(
            Eigen::Translation3d(bolt::Vec<3>{
                array6[0].as<double>(),
                array6[1].as<double>(),
                array6[2].as<double>()
            })
            * Eigen::AngleAxisd(
                array6[5].as<double>() * M_PI/180, bolt::Vec<3>::UnitZ())
            * Eigen::AngleAxisd(
                array6[4].as<double>() * M_PI/180, bolt::Vec<3>::UnitY())
            * Eigen::AngleAxisd(
                array6[3].as<double>() * M_PI/180, bolt::Vec<3>::UnitX())
        )); 
    } catch(const YAML::BadConversion&) {
        return bolt::None;
    }
}

bolt::Option<bolt::Vec<>> VectorFromYAML(const YAML::Node& array)
{
    if(!array.IsSequence()) return bolt::None;

    try {
        bolt::Vec<> ret(array.size());
        for(int i = 0; i < array.size(); ++i) {
            ret(i) = array[i].as<double>();
        }
        return bolt::Some(ret);
    } catch(const YAML::BadConversion&) {
        return bolt::None;
    }
}

bolt::Option<bolt::KinematicChain> KinematicChainFromYML(const YAML::Node& yml)
{
    if(!yml.IsSequence()) return bolt::None;

    std::vector<bolt::Unaligned_t<bolt::Vec<6>>> screw_axes;
    bolt::SE3<> T = bolt::SE3<>::Identity();
    for(auto xyzrpy : yml) {
        T = T * TranformFromXYZRPY(xyzrpy).get();
        screw_axes.push_back(bolt::SE3_Ad(T, bolt::Vec<6>{0,0,1,0,0,0}));
    }
    screw_axes.pop_back();

    auto ret = bolt::KinematicChain::make(screw_axes, T);
    if(ret.is_err()) return bolt::None;
    return bolt::Some(ret.get());
}


} // namespace tgc