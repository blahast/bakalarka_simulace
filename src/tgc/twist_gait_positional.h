/**
 * @file
 * @brief
 *
 * @author David Valouch (valouch.david@fel.cvut.cz)
 * @date 2025-09-05
 *
 * @author Štěpán Blaha (blahast2@cvut.cz) - modifications and extensions for uneven terrain
 * @date 2026-12-27
 *
 * @copyright Copyright (c) 2025-2026
 */

#pragma once
#ifndef TGC_TWIST_GAIT_POSITIONAL_H_
#define TGC_TWIST_GAIT_POSITIONAL_H_

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <proxsuite/proxqp/dense/dense.hpp>

#include "bolt/base/option.h"
#include "bolt/kinematics/kinematic_chain.h"
#include "tgc/twist_gait.h"
#include "yaml-cpp/yaml.h"

namespace tgc {

class TwistGait_Positional {
public:
    static constexpr int kMaxLegs = 6;
    static constexpr int kMaxDof = 3;
private:    
    struct {
        bolt::KinematicChain          leg_model;
        std::vector<std::string>      leg_names;
        std::vector<std::string>      leg_joint_names;
        std::vector<bolt::SE3Store<>> leg_Tb;           // Body to leg base transforms
        bolt::VecStore<>              nominal_leg_q;
        double                        leg_z_min;        // Min leg tip Z in body frame [m]
        double                        leg_z_max;        // Max leg tip Z in body frame [m]

        bool                          touchdown_driven;
        bool                          vel_smooth_enable;
        double                        vel_smooth_q;     // Error reduction factor over duration vel_smooth_d
        double                        vel_smooth_d;     // Smoothing time constant [s]

        bolt::MatStore<>              G;
        TwistGait                     gait;

        double                        adm_force_touchdown_threshold; // [N]
        double                        joint_friction_deadband;       // [Nm]
        double                        singular_threshold;            // Damping starts below this Jacobian singular value
        double                        max_damping;                   // Damping at full singularity

        double                        terrain_plane_ema;             // EMA factor for terrain plane filtering
        bool                          height_control;
        double                        height_kp;
        double                        height_max_rate;               // Max tip Z offset velocity [m/s]
        double                        nominal_height;                // Nominal body height above ground [m]

        bool                          adm_enable;
        double                        stance_adm_stiffness;
        double                        stance_adm_damping;            // Computed from damping ratio
        double                        stance_adm_mass;
        double                        swing_adm_stiffness;
        double                        swing_adm_damping;             // Computed from damping ratio
        double                        swing_adm_mass;
        double                        weight_ramp_time_load;         // [s]
        double                        weight_ramp_time_unload;       // [s]
        double                        load_threshold_ratio;          // Fraction of f_cap to consider leg loaded
        double                        max_leg_force_ratio;           // Single leg max Z force as fraction of robot weight

        bool                          adm_robot_weight_compensation;
        double                        adm_robot_mass;
        double                        expected_force_multiplier;
        double                        alpha;                         // QP regularization weight
        double                        beta;                          // QP moment tracking weight
        bool                          com_compensation;              // Center of mass movement compensation

        bool                          posture_stabilization;
        double                        tilt_kp;
        double                        tilt_ki;
        double                        tilt_kd;
        double                        tilt_max_torque;               // [Nm]

        bool                          terrain_adaptation;
        double                        terrain_max_tilt;              // Max allowed target roll/pitch [rad]

        pinocchio::Model              pin_model;                     // Pinocchio robot model
        pinocchio::Data               pin_data;
        std::vector<int>              q_to_pin_idx;
        Eigen::VectorXd               q_pin;

        std::optional<proxsuite::proxqp::dense::QP<double>> qp;

        bolt::VecStore<>              q;
        bolt::Vec<6>                  V_smooth;
        std::vector<bolt::Vec<3>>     tip_forces;       // Tip forces in base frame [N]
        std::vector<double>           expected_fz;      // Expected Z tip forces [N]

        std::vector<double>           adm_pos_z;
        std::vector<double>           adm_vel_z;
        std::vector<bool>             touchdown_detected;
        std::vector<double>           f_max;            // Current QP force upper bounds [N]
        std::vector<double>           f_qp;             // Last QP vertical force solution [N]

        double                        roll_int;
        double                        pitch_int;

        double                        terrain_roll;     // Filtered terrain roll in horizontal frame [rad]
        double                        terrain_pitch;    // Filtered terrain pitch in horizontal frame [rad]
        double                        current_height;   // Estimated body height above terrain plane [m]

        bool                          ik_failed;
        std::vector<bool>             at_z_min;
        std::vector<bool>             at_z_max;

        // Preallocated buffers
        std::vector<Eigen::Vector3d> p_tip_local;
        std::vector<Eigen::Vector3d> p_tip_base;
        std::vector<Eigen::Vector3d> contact_pts_h;
        std::vector<bool>            is_loaded;
        std::vector<bool>            is_unloaded;

        Eigen::Matrix<double, Eigen::Dynamic, 3, 0, kMaxLegs, 3>                     A_plane;
        Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxLegs, 1>                     z_plane;

        Eigen::Matrix<double, 3, Eigen::Dynamic, 0, 3, kMaxLegs>                     A_qp;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxLegs, kMaxLegs> H_qp;
        Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxLegs, 1>                     g_qp;
        Eigen::MatrixXd                                                              C_qp;
        Eigen::VectorXd                                                              l_qp;
        Eigen::VectorXd                                                              u_qp;
        Eigen::VectorXd                                                              x_prev_qp;
    } _self;

    template<typename... Args>
    explicit TwistGait_Positional(Args&&... args) : _self{std::forward<Args>(args)...} {
        reset();
    }

public:
    static bolt::Option<TwistGait_Positional> make(const YAML::Node& yml_data);

    void print_legs() const;
    std::vector<std::string> joint_names() const;

    int n_legs() const { return static_cast<int>(_self.leg_Tb.size()); }
    int n_dof() const { return n_legs() * _self.leg_model.nDof(); }

    void reset();
    bolt::Vec<> nominal_q() const;

    const std::vector<bolt::Vec<3>>& tip_forces() const { return _self.tip_forces; }
    const std::vector<double>& exp_tip_forces() const { return _self.expected_fz; }
    bool is_z_limit_reached() const { return _self.gait.is_z_limit_reached(); }
    bool is_ik_failed() const { return _self.ik_failed; }

    const bolt::VecStore<>& next_q(
        bolt::VecCRef<6> V,
        bolt::VecCRef<> q,
        bolt::VecCRef<> tau,
        bolt::VecCRef<3> base_rpy,
        bolt::VecCRef<3> base_ang_vel,
        double dt);

    const bolt::MatStore<>& gait_correlations() const { return _self.G; }

    // Returns false and keeps the old matrix if new_G is invalid
    bool unsafe_set_gait_correlations(bolt::MatCRef<> new_G) {
        if (!_self.gait.unsafe_set_gait_correlations(new_G)) return false;
        _self.G = new_G;
        return true;
    }

private:
    void update_contact_forces(
        bolt::VecCRef<> q,
        bolt::VecCRef<> tau,
        const std::vector<Eigen::Vector3d>& p_tip_local);

    void update_weight_distribution(
        bolt::VecCRef<> q,
        bolt::VecCRef<3> base_rpy,
        bolt::VecCRef<3> base_ang_vel,
        const Eigen::Matrix3d& R_hb,
        const std::vector<Eigen::Vector3d>& p_tip_base,
        double F_g,
        double f_cap,
        double dt);

    // Applies admittance, clamps tip Z, updates Z-limit flags, solves IK
    
    // Returns true if IK failed on any leg
    bool solve_leg_ik_and_admittance(double f_cap, double dt);

    double apply_admittance(
        double adm_stiffness,
        double adm_damping,
        double adm_mass,
        bolt::VecCRef<3> measured_force,
        double expected_fz,
        double dt,
        int leg_idx);

    bolt::Vec<3> compute_measured_force(
        bolt::VecCRef<> q_leg,
        bolt::VecCRef<> tau_ext_leg,
        const bolt::SE3<>& Tb,
        const Eigen::Vector3d& p_local);

    void distribute_weight(
        const std::vector<double>& f_max,
        double F_g,
        const Eigen::Vector3d& com,
        const Eigen::Matrix3d& R_hb,
        const std::vector<Eigen::Vector3d>& p_tip_base,
        double tau_roll,
        double tau_pitch);
        
    bool estimate_terrain_plane(
        const Eigen::Matrix3d& R_hb,
        const std::vector<Eigen::Vector3d>& p_tip_base);
};

} // namespace tgc

#endif // TGC_TWIST_GAIT_POSITIONAL_H_