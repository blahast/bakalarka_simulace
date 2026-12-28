#include "tgc/twist_gait_positional.h"

#include "tgc/shaping_functions.h"
#include "tgc/twist_gait.h"

#include "bolt/base/expect.h"
#include "bolt/base/option.h"
#include "bolt/eigen/dense.h"
#include "bolt/kinematics/screw.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/parsers/mjcf.hpp>
#include <proxsuite/proxqp/dense/dense.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace tgc {

bolt::Mat<> compute_gait_correlations(double t_stance, double t_swing, bolt::VecCRef<> leg_gait_offset);
Eigen::Map<const bolt::Vec<>> eigen_from_std(const std::vector<double>& v);
bolt::Option<bolt::SE3<>> transform_from_xyzrpy(const YAML::Node& array6);
bolt::Option<bolt::Vec<>> vector_from_yaml(const YAML::Node& array);
bolt::Option<bolt::KinematicChain> kinematic_chain_from_yaml(const YAML::Node& yml);

namespace {

constexpr double kGravity = 9.81;
constexpr double kMax = std::numeric_limits<double>::max();

template<typename T>
T require_param(const YAML::Node& node, const std::string& key, const std::string& section_path)
{
    if (!node || !node.IsMap() || !node[key].IsDefined() || node[key].IsNull()) {
        throw std::runtime_error("Missing required parameter '" + section_path + "." + key + "' in configuration.");
    }
    try {
        return node[key].as<T>();
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("Invalid data type for parameter '" + section_path + "." + key + "': " + e.what());
    }
}

double require_in_range(
    const YAML::Node& node,
    const std::string& key,
    const std::string& path,
    double lo,
    double hi,
    bool lo_open = false,
    bool hi_open = false)
{
    const double v = require_param<double>(node, key, path);
    if (!std::isfinite(v) || v < lo || v > hi || (lo_open && v == lo) || (hi_open && v == hi)) {
        throw std::runtime_error("Parameter '" + path + "." + key + "' = " + std::to_string(v) + " is out of range.");
    }
    return v;
}

double require_finite(const YAML::Node& node, const std::string& key, const std::string& path)
{
    return require_in_range(node, key, path, -kMax, kMax);
}

double require_positive(const YAML::Node& node, const std::string& key, const std::string& path)
{
    return require_in_range(node, key, path, 0.0, kMax, true);
}

double require_non_negative(const YAML::Node& node, const std::string& key, const std::string& path)
{
    return require_in_range(node, key, path, 0.0, kMax);
}

YAML::Node require_section(const YAML::Node& parent, const std::string& key, const std::string& parent_path = "root")
{
    const std::string full_path = (parent_path == "root") ? key : (parent_path + "." + key);
    if (!parent || !parent.IsMap() || !parent[key].IsDefined() || parent[key].IsNull()) {
        throw std::runtime_error("Missing section '" + full_path + "' in configuration.");
    }
    return parent[key];
}

} // namespace

bolt::Option<TwistGait_Positional> TwistGait_Positional::make(const YAML::Node& yml_data)
{
    try {
        auto robot_yml        = require_section(yml_data, "robot");
        double adm_robot_mass = require_positive(robot_yml, "mass", "robot");
        std::string robot_xml = require_param<std::string>(robot_yml, "xml", "robot");

        auto leg_tmpl_yml   = require_section(robot_yml, "leg_template", "robot");
        auto names_yml      = require_section(leg_tmpl_yml, "names", "robot.leg_template");
        auto transforms_yml = require_section(leg_tmpl_yml, "transforms", "robot.leg_template");
        auto nominal_yml    = require_section(leg_tmpl_yml, "nominal", "robot.leg_template");

        if (!names_yml.IsSequence() || !transforms_yml.IsSequence() || !nominal_yml.IsSequence()
            || names_yml.size() + 1 != transforms_yml.size() || names_yml.size() != nominal_yml.size()) {
            throw std::runtime_error("Inconsistent dimensions of 'names', 'transforms', and 'nominal' in 'robot.leg_template'.");
        }

        auto leg_model_opt = kinematic_chain_from_yaml(transforms_yml);
        if (leg_model_opt.is_none()) {
            throw std::runtime_error("Failed to build kinematic chain from 'robot.leg_template.transforms'.");
        }
        auto leg_model = leg_model_opt.get();
        if (leg_model.nDof() > kMaxDof) {
            throw std::runtime_error("Leg DOF exceeds kMaxDof.");
        }

        auto nominal_opt = vector_from_yaml(nominal_yml);
        if (nominal_opt.is_none()) {
            throw std::runtime_error("Failed to parse vector 'robot.leg_template.nominal'.");
        }
        bolt::Vec<> nominal_leg_q = (M_PI / 180.0) * nominal_opt.get();

        double wsr       = require_positive(leg_tmpl_yml, "ws_radius", "robot.leg_template");
        double leg_z_min = require_finite(leg_tmpl_yml, "z_min", "robot.leg_template");
        double leg_z_max = require_finite(leg_tmpl_yml, "z_max", "robot.leg_template");

        if (leg_z_min >= leg_z_max) {
            throw std::runtime_error("'robot.leg_template.z_min' must be less than 'robot.leg_template.z_max'.");
        }

        std::vector<std::string> leg_joint_names;
        for (const auto& jn : names_yml) {
            leg_joint_names.push_back(jn.as<std::string>());
        }

        auto legs_yml = require_section(robot_yml, "legs", "robot");
        if (!legs_yml.IsSequence() || legs_yml.size() == 0 || legs_yml.size() > static_cast<size_t>(kMaxLegs)) {
            throw std::runtime_error("Section 'robot.legs' must not be empty or exceed the maximum number of legs.");
        }

        std::vector<bolt::Unaligned_t<bolt::SE3<>>> leg_Tb;
        std::vector<std::string> leg_names;
        std::vector<double> leg_gait_offset;

        for (size_t idx = 0; idx < legs_yml.size(); ++idx) {
            const std::string path = "robot.legs[" + std::to_string(idx) + "]";
            const auto& leg = legs_yml[idx];

            auto base_yml = require_section(leg, "base", path);
            auto base_T_opt = transform_from_xyzrpy(base_yml);
            if (base_T_opt.is_none()) {
                throw std::runtime_error("Invalid transform in '" + path + ".base'.");
            }
            leg_Tb.emplace_back(base_T_opt.get());
            leg_names.push_back(require_param<std::string>(leg, "name", path));
            leg_gait_offset.push_back(require_finite(leg, "offset", path));
        }

        auto gait_yml                = require_section(yml_data, "gait");
        double t_stance              = require_positive(gait_yml, "stance", "gait");
        double t_swing               = require_positive(gait_yml, "swing", "gait");
        double step_h                = require_non_negative(gait_yml, "step_height", "gait");
        double search_vel            = require_non_negative(gait_yml, "search_vel", "gait");
        bool touchdown_driven        = require_param<bool>(gait_yml, "touchdown_driven", "gait");
        double stance_centering_gain = require_non_negative(gait_yml, "stance_centering_gain", "gait");
        double swing_asymmetry       = require_in_range(gait_yml, "swing_asymmetry", "gait", 0.0, 1.0, false, true);
        auto smooth_yml              = require_section(gait_yml, "vel_smoothing", "gait");
        bool vel_smooth_enable       = require_param<bool>(smooth_yml, "enable", "gait.vel_smoothing");
        double vel_smooth_q          = require_in_range(smooth_yml, "q", "gait.vel_smoothing", 0.0, 1.0, true, true);
        double vel_smooth_d          = require_positive(smooth_yml, "d", "gait.vel_smoothing");

        if (search_vel <= 0.0) {
            throw std::runtime_error("'gait.search_vel' must be positive.");
        }

        auto force_yml                       = require_section(yml_data, "force_estimation");
        double adm_force_touchdown_threshold = require_non_negative(force_yml, "touchdown_threshold", "force_estimation");
        double joint_friction_deadband       = require_non_negative(force_yml, "joint_friction_deadband", "force_estimation");
        double singular_threshold            = require_positive(force_yml, "singular_threshold", "force_estimation");
        double max_damping                   = require_positive(force_yml, "max_damping", "force_estimation");

        auto terrain_est_yml     = require_section(yml_data, "terrain_estimator");
        double terrain_plane_ema = require_in_range(terrain_est_yml, "plane_ema", "terrain_estimator", 0.0, 1.0, true);

        auto height_yml        = require_section(yml_data, "height_control");
        bool   height_control  = require_param<bool>(height_yml, "enable", "height_control");
        double height_kp       = require_non_negative(height_yml, "kp", "height_control");
        double height_max_rate = require_non_negative(height_yml, "max_rate", "height_control");

        auto adm_yml     = require_section(yml_data, "admittance");
        auto stance_yml  = require_section(adm_yml, "stance", "admittance");
        auto swing_yml   = require_section(adm_yml, "swing", "admittance");
        auto weight_yml  = require_section(adm_yml, "weight_compensation", "admittance");
        auto tilt_yml    = require_section(weight_yml, "tilt_control", "admittance.weight_compensation");
        auto terrain_yml = require_section(tilt_yml, "terrain_adaptation", "admittance.weight_compensation.tilt_control");

        bool   adm_enable              = require_param<bool>(adm_yml, "enable", "admittance");
        double weight_ramp_time_load   = require_non_negative(adm_yml, "ramp_time_load", "admittance");
        double weight_ramp_time_unload = require_non_negative(adm_yml, "ramp_time_unload", "admittance");
        double load_threshold_ratio    = require_in_range(adm_yml, "load_threshold_ratio", "admittance", 0.0, 1.0);
        double max_leg_force_ratio     = require_in_range(adm_yml, "max_leg_force_ratio", "admittance", 0.0, 1.0, true);

        double stance_adm_stiffness = require_positive(stance_yml, "stiffness", "admittance.stance");
        double stance_damping_ratio = require_positive(stance_yml, "damping_ratio", "admittance.stance");
        double stance_adm_mass      = require_positive(stance_yml, "mass", "admittance.stance");
        double stance_adm_damping   = stance_damping_ratio * 2.0 * std::sqrt(stance_adm_stiffness * stance_adm_mass);

        double swing_adm_stiffness  = require_positive(swing_yml, "stiffness", "admittance.swing");
        double swing_damping_ratio  = require_positive(swing_yml, "damping_ratio", "admittance.swing");
        double swing_adm_mass       = require_positive(swing_yml, "mass", "admittance.swing");
        double swing_adm_damping    = swing_damping_ratio * 2.0 * std::sqrt(swing_adm_stiffness * swing_adm_mass);

        bool   adm_robot_weight_compensation = require_param<bool>(weight_yml, "enable", "admittance.weight_compensation");
        double expected_force_multiplier     = require_non_negative(weight_yml, "expected_force_multiplier", "admittance.weight_compensation");
        double alpha                         = require_positive(weight_yml, "alpha", "admittance.weight_compensation");
        double beta                          = require_non_negative(weight_yml, "beta", "admittance.weight_compensation");
        bool   com_compensation              = require_param<bool>(weight_yml, "com_compensation", "admittance.weight_compensation");

        bool   posture_stabilization = require_param<bool>(tilt_yml, "enable", "admittance.weight_compensation.tilt_control");
        double tilt_kp               = require_non_negative(tilt_yml, "kp", "admittance.weight_compensation.tilt_control");
        double tilt_ki               = require_non_negative(tilt_yml, "ki", "admittance.weight_compensation.tilt_control");
        double tilt_kd               = require_non_negative(tilt_yml, "kd", "admittance.weight_compensation.tilt_control");
        double tilt_max_torque       = require_non_negative(tilt_yml, "max_torque", "admittance.weight_compensation.tilt_control");

        bool   terrain_adaptation = require_param<bool>(terrain_yml, "enable", "admittance.weight_compensation.tilt_control.terrain_adaptation");
        double terrain_max_tilt   = require_in_range(terrain_yml, "max_tilt_deg", "admittance.weight_compensation.tilt_control.terrain_adaptation", 0.0, 89.0) * (M_PI / 180.0);

        pinocchio::Model pin_model;
        pinocchio::Data pin_data;
        std::vector<int> q_to_pin_idx;
        Eigen::VectorXd q_pin;

        if (adm_enable && adm_robot_weight_compensation && com_compensation) {
            if (robot_xml.empty()) {
                throw std::runtime_error("'robot.xml' is empty.");
            }
            pinocchio::mjcf::buildModel(robot_xml, pin_model);
            pin_data = pinocchio::Data(pin_model);
            q_pin = pinocchio::neutral(pin_model);

            for (const auto& ln : leg_names) {
                for (const auto& jn : leg_joint_names) {
                    const std::string full_name = jn + "_" + ln;
                    if (!pin_model.existJointName(full_name)) {
                        throw std::runtime_error("Joint '" + full_name + "' not found in Pinocchio model '" + robot_xml + "'.");
                    }
                    const pinocchio::JointIndex jid = pin_model.getJointId(full_name);
                    q_to_pin_idx.push_back(pin_model.joints[jid].idx_q());
                }
            }
        }

        bolt::Mat<> C = compute_gait_correlations(t_stance, t_swing, eigen_from_std(leg_gait_offset));

        std::vector<bolt::SE3<>> T0;
        double nominal_z_sum = 0.0;
        for (size_t i = 0; i < leg_Tb.size(); ++i) {
            T0.emplace_back(leg_Tb[i] * leg_model.FK(nominal_leg_q));
            nominal_z_sum += T0.back().translation().z();
        }
        const double nominal_height = -nominal_z_sum / static_cast<double>(T0.size());

        const double load_time = (adm_enable && touchdown_driven) ? (load_threshold_ratio * weight_ramp_time_load) : 0.0;
        const double unload_scale = std::min(1.0, 1.0 / (static_cast<double>(T0.size()) * max_leg_force_ratio));
        const double unload_time = (adm_enable && touchdown_driven) ? (unload_scale * weight_ramp_time_unload) : 0.0;

        auto gait_res = TwistGait::make(
            StrideCos(),
            LiftSin(),
            GainCos(),
            C,
            t_swing,
            step_h,
            wsr,
            T0,
            touchdown_driven,
            search_vel,
            load_time,
            unload_time,
            stance_centering_gain,
            swing_asymmetry);

        if (gait_res.is_err()) {
            throw std::runtime_error("Failed to initialize internal TwistGait controller.");
        }

        return bolt::Some(TwistGait_Positional(
            leg_model,
            leg_names,
            leg_joint_names,
            leg_Tb,
            nominal_leg_q,
            leg_z_min,
            leg_z_max,
            touchdown_driven,
            vel_smooth_enable,
            vel_smooth_q,
            vel_smooth_d,
            C,
            gait_res.get(),
            adm_force_touchdown_threshold,
            joint_friction_deadband,
            singular_threshold,
            max_damping,
            terrain_plane_ema,
            height_control,
            height_kp,
            height_max_rate,
            nominal_height,
            adm_enable,
            stance_adm_stiffness,
            stance_adm_damping,
            stance_adm_mass,
            swing_adm_stiffness,
            swing_adm_damping,
            swing_adm_mass,
            weight_ramp_time_load,
            weight_ramp_time_unload,
            load_threshold_ratio,
            max_leg_force_ratio,
            adm_robot_weight_compensation,
            adm_robot_mass,
            expected_force_multiplier,
            alpha,
            beta,
            com_compensation,
            posture_stabilization,
            tilt_kp,
            tilt_ki,
            tilt_kd,
            tilt_max_torque,
            terrain_adaptation,
            terrain_max_tilt,
            pin_model,
            pin_data,
            q_to_pin_idx,
            q_pin));

    } catch (const std::exception& e) {
        std::cerr << "[TwistGait_Positional::make] Configuration error: " << e.what() << std::endl;
        return bolt::None;
    }
}

void TwistGait_Positional::reset()
{
    const int n = n_legs();

    _self.gait.reset();
    _self.q = nominal_q();
    _self.V_smooth.setZero();

    _self.adm_pos_z.assign(n, 0.0);
    _self.adm_vel_z.assign(n, 0.0);
    _self.tip_forces.assign(n, bolt::Vec<3>::Zero());
    _self.expected_fz.assign(n, 0.0);
    _self.touchdown_detected.assign(n, true);

    _self.f_max.assign(n, 0.0);
    _self.f_qp.assign(n, 0.0);

    _self.roll_int = 0.0;
    _self.pitch_int = 0.0;

    _self.terrain_roll = 0.0;
    _self.terrain_pitch = 0.0;
    _self.current_height = _self.nominal_height;

    _self.ik_failed = false;
    _self.at_z_min.assign(n, false);
    _self.at_z_max.assign(n, false);

    _self.p_tip_local.assign(n, Eigen::Vector3d::Zero());
    _self.p_tip_base.assign(n, Eigen::Vector3d::Zero());
    _self.contact_pts_h.reserve(n);
    _self.is_loaded.assign(n, false);
    _self.is_unloaded.assign(n, true);

    _self.A_plane.setZero(n, 3);
    _self.z_plane.setZero(n);

    _self.A_qp.setZero(3, n);
    _self.H_qp.setIdentity(n, n);
    _self.g_qp.setZero(n);
    _self.C_qp = Eigen::MatrixXd::Identity(n, n);
    _self.l_qp.setZero(n);
    _self.u_qp.setZero(n);
    _self.x_prev_qp.setZero(n);

    _self.qp.emplace(n, 0, n);
    _self.qp->settings.eps_abs = 1e-4;
    _self.qp->settings.eps_rel = 1e-4;
    _self.qp->settings.max_iter = 200;
    _self.qp->settings.initial_guess = proxsuite::proxqp::InitialGuessStatus::WARM_START;
    _self.qp->init(_self.H_qp, _self.g_qp, proxsuite::nullopt, proxsuite::nullopt, _self.C_qp, _self.l_qp, _self.u_qp);
}

void TwistGait_Positional::print_legs() const
{
    for (const auto& ln : _self.leg_names) {
        std::cout << ln << std::endl;
        for (const auto& jn : _self.leg_joint_names) {
            std::cout << '\t' << jn << "_" << ln << std::endl;
        }
    }
}

std::vector<std::string> TwistGait_Positional::joint_names() const
{
    std::vector<std::string> names;
    for (const auto& ln : _self.leg_names) {
        for (const auto& jn : _self.leg_joint_names) {
            names.push_back(jn + "_" + ln);
        }
    }
    return names;
}

bolt::Vec<> TwistGait_Positional::nominal_q() const
{
    bolt::Vec<> q(n_dof());
    for (int i = 0; i < q.size(); i += _self.leg_model.nDof()) {
        q.segment(i, _self.leg_model.nDof()) = _self.nominal_leg_q;
    }
    return q;
}

void TwistGait_Positional::update_contact_forces(
    bolt::VecCRef<> q,
    bolt::VecCRef<> tau,
    const std::vector<Eigen::Vector3d>& p_tip_local)
{
    if (!_self.adm_enable && !_self.touchdown_driven) {
        _self.touchdown_detected.assign(n_legs(), false);
        return;
    }

    const int dof_per_leg = _self.leg_model.nDof();
    for (int i = 0; i < n_legs(); ++i) {
        const auto q_i = q.segment(i * dof_per_leg, dof_per_leg);
        const auto tau_i = tau.segment(i * dof_per_leg, dof_per_leg);
        _self.tip_forces[i] = compute_measured_force(q_i, tau_i, _self.leg_Tb[i], p_tip_local[i]);

        auto phase_opt = _self.gait.phase(i);
        if (phase_opt.is_some() && phase_opt.get() <= TwistGait::kTouchdownPhaseThreshold) {
            _self.touchdown_detected[i] = false;
        } else if (_self.tip_forces[i].z() > _self.adm_force_touchdown_threshold) {
            _self.touchdown_detected[i] = true;
        }
    }
}

void TwistGait_Positional::update_weight_distribution(
    bolt::VecCRef<> q,
    bolt::VecCRef<3> base_rpy,
    bolt::VecCRef<3> base_ang_vel,
    const Eigen::Matrix3d& R_hb,
    const std::vector<Eigen::Vector3d>& p_tip_base,
    double F_g,
    double f_cap,
    double dt)
{
    for (int i = 0; i < n_legs(); ++i) {
        const bool should_load = (_self.gait.is_stance(i) || (_self.touchdown_driven && _self.touchdown_detected[i])) && !_self.gait.is_unloading(i);
        const double target = should_load ? f_cap : 0.0;
        const double ramp_time = (target < _self.f_max[i]) ? _self.weight_ramp_time_unload : _self.weight_ramp_time_load;
        const double rate = (ramp_time > 0.0) ? (f_cap / ramp_time) : 1e9;

        if (target < _self.f_max[i]) {
            if (_self.adm_robot_weight_compensation) {
                _self.f_max[i] = std::min(_self.f_max[i], _self.f_qp[i]);
            }
            _self.f_max[i] = std::max(target, _self.f_max[i] - rate * dt);
        } else {
            _self.f_max[i] = std::min(target, _self.f_max[i] + rate * dt);
        }
    }

    if (!_self.adm_robot_weight_compensation) {
        _self.expected_fz.assign(n_legs(), 0.0);
        return;
    }

    // Compute COM position in base frame
    Eigen::Vector3d com = Eigen::Vector3d::Zero();
    if (_self.com_compensation) {
        const Eigen::Index n_map = std::min(q.size(), static_cast<Eigen::Index>(_self.q_to_pin_idx.size()));
        for (Eigen::Index i = 0; i < n_map; ++i) {
            _self.q_pin[_self.q_to_pin_idx[i]] = q[i];
        }
        com = pinocchio::centerOfMass(_self.pin_model, _self.pin_data, _self.q_pin);
        if (_self.pin_data.oMi.size() > 1) {
            com = _self.pin_data.oMi[1].actInv(com);
        }
    }

    // Roll and pitch stabilization using torques
    double tau_roll = 0.0;
    double tau_pitch = 0.0;
    if (_self.posture_stabilization) {
        const double target_roll = _self.terrain_adaptation ? _self.terrain_roll : 0.0;
        const double target_pitch = _self.terrain_adaptation ? _self.terrain_pitch : 0.0;
        const double roll_err = base_rpy.x() - target_roll;
        const double pitch_err = base_rpy.y() - target_pitch;
        const Eigen::Vector3d ang_vel_h = R_hb * base_ang_vel; // Angular velocity in horizontal frame

        if (_self.tilt_ki > 1e-6) { // Division by zero protection
            const double max_int = _self.tilt_max_torque / _self.tilt_ki;
            _self.roll_int = std::clamp(_self.roll_int + roll_err * dt, -max_int, max_int);
            _self.pitch_int = std::clamp(_self.pitch_int + pitch_err * dt, -max_int, max_int);
        }

        tau_roll = std::clamp(
            -(_self.tilt_kp * roll_err + _self.tilt_ki * _self.roll_int + _self.tilt_kd * ang_vel_h.x()),
            -_self.tilt_max_torque,
            _self.tilt_max_torque);
        tau_pitch = std::clamp(
            -(_self.tilt_kp * pitch_err + _self.tilt_ki * _self.pitch_int + _self.tilt_kd * ang_vel_h.y()),
            -_self.tilt_max_torque,
            _self.tilt_max_torque);
    }

    // Update expected forces if any leg has a non zero maximum force
    const bool any_cap = std::any_of(_self.f_max.begin(), _self.f_max.end(), [](double f) { return f > 0.0; });
    for (double& f : _self.f_qp) f = 0.0;
    if (any_cap) {
        distribute_weight(_self.f_max, F_g, com, R_hb, p_tip_base, tau_roll, tau_pitch);
    }

    // Transform expected forces to base frame
    for (int i = 0; i < n_legs(); ++i) {
        _self.expected_fz[i] = _self.expected_force_multiplier * R_hb(2, 2) * _self.f_qp[i];
    }
}

bool TwistGait_Positional::solve_leg_ik_and_admittance(double f_cap, double dt)
{
    const int dof_per_leg = _self.leg_model.nDof();
    bool ik_failed = false;

    for (int i = 0; i < n_legs(); ++i) {
        const auto& Tt = _self.gait.T_tip()[i];
        const auto& Tb = _self.leg_Tb[i];
        auto qli = _self.q.segment(i * dof_per_leg, dof_per_leg);

        bolt::Vec<3> p_adj = Tt.translation();

        if (_self.adm_enable) {
            const double ratio = (f_cap > 1e-6) ? (_self.f_max[i] / f_cap) : 0.0;
            const double stiffness = _self.swing_adm_stiffness + ratio * (_self.stance_adm_stiffness - _self.swing_adm_stiffness);
            const double damping = _self.swing_adm_damping + ratio * (_self.stance_adm_damping - _self.swing_adm_damping);
            const double mass = _self.swing_adm_mass + ratio * (_self.stance_adm_mass - _self.swing_adm_mass);

            p_adj.z() += apply_admittance(stiffness, damping, mass, _self.tip_forces[i], _self.expected_fz[i], dt, i);
        }

        const double z_unclamped = p_adj.z();
        p_adj.z() = std::clamp(z_unclamped, _self.leg_z_min, _self.leg_z_max);

        // Anti-windup for admittance at Z limits
        if (_self.adm_enable && p_adj.z() != z_unclamped) {
            _self.adm_pos_z[i] = p_adj.z() - Tt.translation().z();
            if ((p_adj.z() >= _self.leg_z_max && _self.adm_vel_z[i] > 0.0) || (p_adj.z() <= _self.leg_z_min && _self.adm_vel_z[i] < 0.0)) {
                _self.adm_vel_z[i] = 0.0;
            }
        }

        _self.at_z_min[i] = (p_adj.z() <= _self.leg_z_min);
        _self.at_z_max[i] = (p_adj.z() >= _self.leg_z_max);

        auto ik = _self.leg_model.IK(Tb.inverse() * p_adj, qli);
        if (ik.is_err()) {
            if (!_self.ik_failed) {
                std::cerr << "[TwistGait_Positional::next_q] IK failure on leg " << _self.leg_names[i] << '\n';
            }
            ik_failed = true;
        } else {
            qli = ik.get();
        }
    }

    return ik_failed;
}

const bolt::VecStore<>& TwistGait_Positional::next_q(
    bolt::VecCRef<6> V,
    bolt::VecCRef<> q,
    bolt::VecCRef<> tau,
    bolt::VecCRef<3> base_rpy,
    bolt::VecCRef<3> base_ang_vel,
    double dt)
{
    bolt::expect(bolt::Linear(V).z() == 0.0 && bolt::Angular(V).x() == 0.0 && bolt::Angular(V).y() == 0.0,"Command velocity should be planar.");
    bolt::expect(q.size() == n_dof() && tau.size() == n_dof(), "Invalid q or tau size.");

    // Precompute FK
    const int dof_per_leg = _self.leg_model.nDof();
    for (int i = 0; i < n_legs(); ++i) {
        const auto q_leg = q.segment(i * dof_per_leg, dof_per_leg);
        _self.p_tip_local[i] = _self.leg_model.FK(q_leg).translation();
        _self.p_tip_base[i] = _self.leg_Tb[i] * _self.p_tip_local[i];
    }

    const double F_g = _self.adm_robot_mass * kGravity;
    const double f_cap = _self.max_leg_force_ratio * F_g;

    update_contact_forces(q, tau, _self.p_tip_local);

    // Rotation from base frame to horizontal frame
    const Eigen::Matrix3d R_hb =
        (Eigen::AngleAxisd(base_rpy.y(), Eigen::Vector3d::UnitY())
         * Eigen::AngleAxisd(base_rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();

    const bool need_terrain_estimate = _self.height_control
        || (_self.adm_enable && _self.adm_robot_weight_compensation && _self.posture_stabilization && _self.terrain_adaptation);
    const bool height_estimate_valid = need_terrain_estimate && estimate_terrain_plane(R_hb, _self.p_tip_base);

    double dz_ref = 0.0;
    if (_self.height_control && height_estimate_valid) {
        const double height_err = _self.nominal_height - _self.current_height;
        dz_ref = std::clamp(-_self.height_kp * height_err, -_self.height_max_rate, _self.height_max_rate);
        for (int i = 0; i < n_legs(); ++i) {
            if (_self.gait.is_stance(i)) {
                // Prevent height control from driving stance legs past Z limits
                if (_self.at_z_min[i]) dz_ref = std::max(dz_ref, 0.0);
                if (_self.at_z_max[i]) dz_ref = std::min(dz_ref, 0.0);
            }
        }
    }

    if (_self.adm_enable) {
        update_weight_distribution(q, base_rpy, base_ang_vel, R_hb, _self.p_tip_base, F_g, f_cap, dt);
    }

    for (int i = 0; i < n_legs(); ++i) {
        if (_self.adm_enable) {
            _self.is_loaded[i] = _self.touchdown_detected[i] && (_self.f_max[i] >= _self.load_threshold_ratio * f_cap);
            _self.is_unloaded[i] = (_self.f_max[i] <= 1e-6);
        } else {
            _self.is_loaded[i] = _self.touchdown_detected[i];
            _self.is_unloaded[i] = true;
        }
    }

    bolt::Vec<6> V_cmd = V;
    if (_self.ik_failed) {
        V_cmd.setZero();
        _self.V_smooth.setZero();
        dz_ref = 0.0;
    } else if (_self.vel_smooth_enable) {
        const double decay = std::pow(1.0 - _self.vel_smooth_q, dt / _self.vel_smooth_d);
        _self.V_smooth = decay * _self.V_smooth + (1.0 - decay) * V;
        V_cmd = _self.V_smooth;
    }

    _self.gait.step(V_cmd, dt, _self.touchdown_detected, _self.is_loaded, _self.is_unloaded, _self.at_z_min, dz_ref);

    const bool failed = solve_leg_ik_and_admittance(f_cap, dt);
    _self.ik_failed = failed || (_self.ik_failed && !V.isZero(TwistGait::kVelEps));

    return _self.q;
}

bool TwistGait_Positional::estimate_terrain_plane(
    const Eigen::Matrix3d& R_hb,
    const std::vector<Eigen::Vector3d>& p_tip_base)
{
    const int n = n_legs();
    _self.contact_pts_h.clear();

    for (int i = 0; i < n; ++i) {
        const bool in_contact = (_self.adm_enable || _self.touchdown_driven) ? _self.touchdown_detected[i] : _self.gait.is_stance(i);
        if (in_contact) {
            _self.contact_pts_h.push_back(R_hb * p_tip_base[i]);
        }
    }

    if (_self.contact_pts_h.size() < 3) {
        return false;
    }

    // Construct least squares problem
    const int m = static_cast<int>(_self.contact_pts_h.size());
    auto A = _self.A_plane.topRows(m);
    auto z = _self.z_plane.head(m);
    for (int i = 0; i < m; ++i) {
        A(i, 0) = _self.contact_pts_h[i].x();
        A(i, 1) = _self.contact_pts_h[i].y();
        A(i, 2) = 1.0;
        z(i) = _self.contact_pts_h[i].z();
    }

    // Fit plane
    Eigen::ColPivHouseholderQR<decltype(_self.A_plane)> qr(A);
    qr.setThreshold(1e-6);
    if (qr.rank() < 3) {
        return false;
    }

    const Eigen::Vector3d coeffs = qr.solve(z);
    Eigen::Vector3d n_h(-coeffs(0), -coeffs(1), 1.0);
    n_h.normalize(); // Normal vector

    const double raw_roll = std::clamp(std::asin(std::clamp(-n_h.y(), -1.0, 1.0)), -_self.terrain_max_tilt, _self.terrain_max_tilt);
    const double raw_pitch = std::clamp(std::atan2(n_h.x(), n_h.z()), -_self.terrain_max_tilt, _self.terrain_max_tilt);
    const double raw_height = -coeffs(2) * n_h.z();

    const double alpha = _self.terrain_plane_ema;
    _self.terrain_roll = alpha * raw_roll + (1.0 - alpha) * _self.terrain_roll;
    _self.terrain_pitch = alpha * raw_pitch + (1.0 - alpha) * _self.terrain_pitch;
    _self.current_height = alpha * raw_height + (1.0 - alpha) * _self.current_height;

    return true;
}

void TwistGait_Positional::distribute_weight(
    const std::vector<double>& f_max,
    double F_g,
    const Eigen::Vector3d& com,
    const Eigen::Matrix3d& R_hb,
    const std::vector<Eigen::Vector3d>& p_tip_base,
    double tau_roll,
    double tau_pitch)
{
    const int n = n_legs();
    const Eigen::Vector3d com_h = R_hb * com; // COM in horizontal frame

    for (int i = 0; i < n; ++i) {
        const Eigen::Vector3d p_h = R_hb * p_tip_base[i];
        _self.A_qp(0, i) = 1.0;
        _self.A_qp(1, i) = p_h.y();
        _self.A_qp(2, i) = p_h.x();
    }

    const Eigen::Vector3d B(F_g, F_g * com_h.y() + tau_roll, F_g * com_h.x() - tau_pitch);
    const Eigen::Vector3d Q(1.0, _self.beta, _self.beta);

    _self.H_qp.noalias() = _self.A_qp.transpose() * Q.asDiagonal() * _self.A_qp;
    _self.H_qp.diagonal().array() += _self.alpha;
    _self.g_qp.noalias() = -_self.A_qp.transpose() * Q.cwiseProduct(B);
    _self.u_qp = Eigen::Map<const Eigen::VectorXd>(f_max.data(), n);

    _self.x_prev_qp = _self.qp->results.x;
    _self.qp->update(_self.H_qp, _self.g_qp, proxsuite::nullopt, proxsuite::nullopt, proxsuite::nullopt, proxsuite::nullopt, _self.u_qp, true);
    _self.qp->solve(_self.x_prev_qp, proxsuite::nullopt, proxsuite::nullopt);

    const auto status = _self.qp->results.info.status;
    if (status == proxsuite::proxqp::QPSolverOutput::PROXQP_SOLVED
        || (status == proxsuite::proxqp::QPSolverOutput::PROXQP_MAX_ITER_REACHED && _self.qp->results.x.allFinite())) {
        for (int i = 0; i < n; ++i) {
            _self.f_qp[i] = std::clamp(_self.qp->results.x(i), 0.0, f_max[i]);
        }
    } else {
        int k = 0;
        for (int i = 0; i < n; ++i) {
            if (f_max[i] > 0.0) ++k;
        }
        for (int i = 0; i < n; ++i) {
            _self.f_qp[i] = (f_max[i] > 0.0) ? std::min(F_g / k, f_max[i]) : 0.0;
        }
        std::cerr << "[TwistGait_Positional::distribute_weight] QP failed, using uniform fallback.\n";
    }
}

double TwistGait_Positional::apply_admittance(
    double adm_stiffness,
    double adm_damping,
    double adm_mass,
    bolt::VecCRef<3> measured_force,
    double expected_fz,
    double dt,
    int leg_idx)
{
    if (adm_mass <= 1e-6) {
        return 0.0;
    }

    const double measured_fz = measured_force.z();
    const double delta_f_z = _self.adm_robot_weight_compensation ? (measured_fz - expected_fz) : measured_fz;

    // Semi-implicit Euler integration
    const double a_z = (delta_f_z - adm_damping * _self.adm_vel_z[leg_idx] - adm_stiffness * _self.adm_pos_z[leg_idx]) / adm_mass;
    _self.adm_vel_z[leg_idx] += a_z * dt;
    _self.adm_pos_z[leg_idx] += _self.adm_vel_z[leg_idx] * dt;

    return _self.adm_pos_z[leg_idx];
}

bolt::Vec<3> TwistGait_Positional::compute_measured_force(
    bolt::VecCRef<> q_leg,
    bolt::VecCRef<> tau_ext_leg,
    const bolt::SE3<>& Tb,
    const Eigen::Vector3d& p_local)
{
    const double friction_loss = _self.joint_friction_deadband;
    const Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxDof, 1> tau_active = tau_ext_leg.unaryExpr([friction_loss](double tau) {
        if (tau > friction_loss) return tau - friction_loss;
        if (tau < -friction_loss) return tau + friction_loss;
        return 0.0;
    });

    const bolt::Mat<6, -1, double> jac = _self.leg_model.J(q_leg);
    const Eigen::Matrix<double, 3, Eigen::Dynamic, 0, 3, kMaxDof> jac_linear = jac.bottomRows<3>() + jac.topRows<3>().colwise().cross(p_local);

    // Damped least squares
    const Eigen::Matrix3d JJt = jac_linear * jac_linear.transpose();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(JJt, Eigen::EigenvaluesOnly);
    const double sigma_min = std::sqrt(std::max(0.0, es.eigenvalues()(0)));

    double lambda_sq = 0.0;
    if (sigma_min < _self.singular_threshold) {
        const double r = sigma_min / _self.singular_threshold;
        lambda_sq = (1.0 - r * r) * _self.max_damping * _self.max_damping;
    }

    const Eigen::Vector3d J_tau = jac_linear * tau_active;
    const bolt::Vec<3> tip_force_local = (JJt + lambda_sq * Eigen::Matrix3d::Identity()).ldlt().solve(J_tau);
    return Tb.rotation() * tip_force_local;
}

bolt::Mat<> compute_gait_correlations(double t_stance, double t_swing, bolt::VecCRef<> leg_gait_offset)
{
    const int n = static_cast<int>(leg_gait_offset.size());

    bolt::Mat<> C(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double offset = std::abs(leg_gait_offset[i] - leg_gait_offset[j]);
            if (offset >= t_swing) offset = std::abs(offset - t_stance - t_swing);
            C(i, j) = C(j, i) = (offset < t_swing) ? (1.0 - 2.0 * offset / t_swing) : -1.0;
        }
    }

    return C;
}

Eigen::Map<const bolt::Vec<>> eigen_from_std(const std::vector<double>& v)
{
    return Eigen::Map<const bolt::Vec<>>(v.data(), static_cast<Eigen::Index>(v.size()));
}

bolt::Option<bolt::SE3<>> transform_from_xyzrpy(const YAML::Node& array6)
{
    if (!array6.IsSequence() || array6.size() != 6) return bolt::None;

    try {
        return bolt::Some(bolt::SE3<>(
            Eigen::Translation3d(bolt::Vec<3>{
                array6[0].as<double>(),
                array6[1].as<double>(),
                array6[2].as<double>()
            })
            * Eigen::AngleAxisd(array6[5].as<double>() * M_PI / 180.0, bolt::Vec<3>::UnitZ())
            * Eigen::AngleAxisd(array6[4].as<double>() * M_PI / 180.0, bolt::Vec<3>::UnitY())
            * Eigen::AngleAxisd(array6[3].as<double>() * M_PI / 180.0, bolt::Vec<3>::UnitX())));
    } catch (const YAML::BadConversion&) {
        return bolt::None;
    }
}

bolt::Option<bolt::Vec<>> vector_from_yaml(const YAML::Node& array)
{
    if (!array.IsSequence()) return bolt::None;

    try {
        bolt::Vec<> ret(static_cast<Eigen::Index>(array.size()));
        for (size_t i = 0; i < array.size(); ++i) {
            ret(static_cast<Eigen::Index>(i)) = array[i].as<double>();
        }
        return bolt::Some(ret);
    } catch (const YAML::BadConversion&) {
        return bolt::None;
    }
}

bolt::Option<bolt::KinematicChain> kinematic_chain_from_yaml(const YAML::Node& yml)
{
    if (!yml.IsSequence() || yml.size() == 0) return bolt::None;

    std::vector<bolt::Unaligned_t<bolt::Vec<6>>> screw_axes;
    bolt::SE3<> T = bolt::SE3<>::Identity();
    for (const auto& xyzrpy : yml) {
        auto T_step = transform_from_xyzrpy(xyzrpy);
        if (T_step.is_none()) return bolt::None;

        T = T * T_step.get();
        screw_axes.push_back(bolt::SE3_Ad(T, bolt::Vec<6>{0.0, 0.0, 1.0, 0.0, 0.0, 0.0}));
    }
    screw_axes.pop_back();

    auto ret = bolt::KinematicChain::make(screw_axes, T);
    if (ret.is_err()) return bolt::None;
    return bolt::Some(ret.get());
}

} // namespace tgc