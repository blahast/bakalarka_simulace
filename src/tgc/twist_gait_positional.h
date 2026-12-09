/**
 * @file
 * @brief 
 * 
 * @author David Valouch (valouch.david@fel.cvut.cz)
 * @date 2025-09-05
 * 
 * @author Štěpán Blaha (blahast2@cvut.cz) - úpravy a rozšíření
 * @date 2026-12-08
 * 
 * @copyright Copyright (c) 2025-2026
 */

#pragma once
#ifndef TGC_TWIST_GAIT_POSITIONAL_H_
#define TGC_TWIST_GAIT_POSITIONAL_H_

#include "tgc/twist_gait.h"

#include "bolt/base/option.h"
#include "bolt/kinematics/kinematic_chain.h"

#include "yaml-cpp/yaml.h"

#include <utility>
#include <vector>

#include <optional>
#include <proxsuite/proxqp/dense/dense.hpp>

#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>

namespace tgc {

/**
 * @brief 
 */
class TwistGait_Positional {
    struct {

        // Leg kinematics and configuration
        bolt::KinematicChain          leg_model;        // Leg kinematic chain model
        std::vector<std::string>      leg_names;        // Leg names
        std::vector<std::string>      leg_joint_names;  // Leg joint names
        std::vector<bolt::SE3Store<>> leg_Tb;           // Leg base transforms (from body to leg base)
        bolt::VecStore<>              nominal_leg_q;    // Nominal leg joint positions
        double                        ws_r;             // Workspace radius
        double                        leg_z_min;        // Min leg tip Z in body frame
        double                        leg_z_max;        // Max leg tip Z in body frame

        // Gait parameters and controller
        double                        step_h;           // Step height
        double                        t_stance;         // Stance time
        double                        t_swing;          // Swing time
        bool                          touchdown_driven; // Enable touchdown-driven swing -> stance transition

        bolt::VecStore<>              leg_gait_offset;  // Leg gait offsets (phase offsets for each leg)
        bolt::MatStore<>              G;                // Gait correlations
        TwistGait                     gait;             // Twist gait controller (generates leg tip positions)


        // --- Admittance parameters ---

        // General admittance
        bool                          adm_enable;                       // Enable flag for admittance control

        double                        stance_adm_stiffness;             // Admittance stiffness (K)
        double                        stance_adm_damping;               // Admittance damping (B), calculated from ratio
        double                        stance_adm_mass;                  // Admittance mass (M)

        double                        swing_adm_stiffness;              // Admittance stiffness (K)
        double                        swing_adm_damping;                // Admittance damping (B), calculated from ratio
        double                        swing_adm_mass;                   // Admittance mass (M)

        double                        force_ema;                        // Exponential moving average for measured force  
        double                        adm_force_touchdown_threshold;    // Force threshold for touchdown detection

        // Weight compensation
        bool                          adm_robot_weight_compensation;    // Enable flag for robot weight compensation
        double                        adm_robot_mass;                   // Robot mass for weight compensation
        double                        expected_force_multiplier;        // Multiplier for expected force in admittance control
        double                        alpha;                            // Regularization parameter for weight distribution calculation
        double                        beta;                             // Momentum weight for weight distribution calculation
        double                        weight_ramp_time_load;            // Leg weight loading ramp time
        double                        weight_ramp_time_unload;          // Leg weight unloading ramp time

        // CoM compensation
        bool                          CoM_compensation;                 // Enable CoM compensation

        // Roll/pitch controller
        bool                          posture_stabilization;            // Enable roll/pitch stabilization
        double                        tilt_kp;                          // Proportional gain
        double                        tilt_ki;                          // Integral gain
        double                        tilt_kd;                          // Derivative gain
        double                        tilt_max_torque;                  // Max correction torque for roll/pitch stabilization

        // Terrain adaptation
        bool                          terrain_adaptation;               // Enable terrain plane estimation and alignment
        double                        terrain_plane_ema;                // EMA factor for terrain plane filtering
        double                        terrain_max_tilt;                 // Max allowed target roll/pitch [rad]

        // Positional height controller
        bool                          height_control;                   // Enable positional body height controller
        double                        height_kp;                        // Proportional gain for height control
        double                        height_ki;                        // Integral gain for height control
        double                        height_max_offset;                // Max positional Z offset [m]
        double                        nominal_height;                   // Nominal body height above ground [m]

        // Pinocchio dynamics model
        pinocchio::Model              pin_model;                        // Pinocchio rigid body model
        pinocchio::Data               pin_data;                         // Pinocchio pre-allocated data
        std::vector<int>              q_to_pin_idx;                     // Mapping from controller q to Pinocchio q
        Eigen::VectorXd               q_pin;                            // Pre-allocated Pinocchio configuration vector
        bool                          pin_initialized;                  // True if Pinocchio model was loaded

        std::optional<proxsuite::proxqp::dense::QP<double>> qp;         // QP solver

        // --- State Variables ---
        
        // General
        bolt::VecStore<>              q;                    // Current joint angles
        std::vector<bolt::Vec<3>>     tip_forces;           // Tip forces in base frame for all legs
        std::vector<double>           expected_fz;          // Expected Z forces for all legs
        
        // Admittance and contact
        std::vector<double>           adm_pos_z;            // Admittance position state in Z axis
        std::vector<double>           adm_vel_z;            // Admittance velocity state in Z axis
        std::vector<bool>             touchdown_detected;   // True if leg made physical contact during stance
        std::vector<double>           f_max;                // Current max forces for weight distribution computation
        std::vector<double>           f_qp;                 // Last computed forces from QP solver for weight distribution

        // Posture control states
        double                        roll_int;             // Integrated roll error
        double                        pitch_int;            // Integrated pitch error

        // Terrain estimation and height control states
        double                        terrain_roll;         // Filtered terrain roll in horizontal frame
        double                        terrain_pitch;        // Filtered terrain pitch in horizontal frame
        double                        current_height;       // Estimated body height above terrain plane
        double                        height_int;           // Integrated height error for
    } _;
    template<typename... Args>
    explicit TwistGait_Positional(Args&&... args) : _{std::forward<Args>(args)...} {
        reset();
    }
public:
    // Creates a TwistGait_Positional instance from YAML configuration data
    static bolt::Option<TwistGait_Positional> make(const YAML::Node& yml_data);

    void printLegs() const;                         // Prints leg and joint names
    std::vector<std::string> jointNames() const;    // Returns leg and joint names

    inline int nLegs() const { return _.leg_Tb.size(); }                // Returns number of legs
    inline int nDof() const { return nLegs() * _.leg_model.nDof(); }    // Returns number of degrees of freedom (joints)

    void reset();   // Resets the gait controller and joint angles to their initial state

    bolt::Vec<> nominal_q() const; // Returns the nominal joint angles for all legs in a single vector

    // Returns the tip forces in base frame for all legs
    inline const std::vector<bolt::Vec<3>>& tipForces() const {
        return _.tip_forces;
    }

    // Returns the expected tip forces in base frame for all legs
    inline const std::vector<double>& expTipForces() const {
        return _.expected_fz;
    }

    // Returns the next joint angles for all legs
    bolt::Vec<> next_q(
        bolt::VecCRef<6> V,
        bolt::VecCRef<>  q,
        bolt::VecCRef<>  tau,
        bolt::VecCRef<3> base_rpy,
        bolt::VecCRef<3> base_ang_vel,
        double           dt);

    // Returns current gait correlations matrix
    inline const bolt::MatStore<>& gait_correlations() const {
        return _.G;
    }

    // Sets new gait correlations matrix
    inline void unsafe_set_gait_correlations(bolt::MatCRef<> new_G) {
        _.G = new_G;
        _.gait.unsafe_set_gait_correlations(new_G);
    }

private:
    // Applies admittance control based on joint torques
    double apply_admittance(const double adm_stiffness, const double adm_damping, const double adm_mass, bolt::VecCRef<3> measured_force, double expected_fz, double dt, int i);
    
    // Computes the measured force at the tip of leg
    bolt::Vec<3> compute_measured_force(int i, bolt::VecCRef<> tau_ext_leg, const bolt::SE3<>& Tb, bolt::VecCRef<> q);

    // Compute wight distribution using QP solver
    std::vector<double> distribute_weight(const std::vector<double>& f_max, double F_g, const Eigen::Vector3d& com, const Eigen::Matrix3d& R_hb, bolt::VecCRef<> q, double tau_roll, double tau_pitch);

    // Estimates terrain plane roll, pitch, and body height in gravity-aligned frame
    void estimate_terrain_plane(const Eigen::Matrix3d& R_hb, bolt::VecCRef<> q);
};

} // namespace tgc

#endif // TGC_TWIST_GAIT_POSITIONAL_H_