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
#ifndef TGC_TWIST_GAIT_H_
#define TGC_TWIST_GAIT_H_

#include <utility>
#include <vector>

#include "bolt/base/option.h"
#include "bolt/base/result.h"
#include "bolt/eigen/dense.h"

#include "tgc/shaping_functions.h"

namespace tgc {

class TwistGait {
    struct {
        ShapingFunction          a;
        ShapingFunction          b;
        ShapingFunction          c;
        bolt::Mat<-1>            C;
        double                   tau_swing;
        double                   h_swing;
        double                   r_ws;
        std::vector<bolt::SE3<>> T0;
        bool                     touchdown_driven;
        double                   search_vel;
        double                   load_time;
        double                   unload_time;
        double                   t_corr_gain;
        double                   swing_asymmetry;

        double duty_factor;

        std::vector<bolt::SE3<>>          T_tip;
        std::vector<bolt::Vec<6>>         V_tip;
        std::vector<bolt::Option<double>> phi;
        std::vector<bool>                 is_searching;
        std::vector<bool>                 is_unloading;

        // Recovery reflex state
        int                      max_recovery_attempts = 3;
        std::vector<bool>        is_recovering;
        std::vector<int>         recovery_attempts;
        std::vector<bolt::SE3<>> T_recovery_target;
        bool                     z_limit_reached = false;

        // Stance centering feedback state
        std::vector<double>       t_corr;
        std::vector<bolt::Vec<3>> p_touchdown;
        std::vector<bolt::Vec<6>> V_touchdown;
        std::vector<bool>         clean_stance;

        // Preallocated buffers
        bolt::Vec<> tau;
        bolt::Vec<> tau_max;
        bolt::Vec<> tau0;
    } _self;

    template<typename... Args>
    explicit TwistGait(Args&&... args) : _self{std::forward<Args>(args)...} {
        reset();
    }

    static bool is_valid_correlations(bolt::MatCRef<> C, size_t n_legs);

    void record_touchdown(int leg_idx, bolt::VecCRef<6> V, bool halted);

    void handle_touchdown_transitions(
        bolt::VecCRef<6> V,
        const std::vector<bool>& is_in_contact,
        const std::vector<bool>& is_loaded);

    bool update_recovery_reflex(bolt::VecCRef<6> V, const std::vector<bool>& at_z_min);

    void start_leg_swing(int leg_idx, bolt::VecCRef<6> V, double base_fwd, double tau0_i);

    bool update_unloading_transitions(
        bolt::VecCRef<6> V,
        bool halt,
        double base_fwd,
        bolt::VecCRef<> tau0,
        const std::vector<bool>& is_unloaded);

    std::pair<int, double> find_swing_candidate(
        bolt::VecCRef<6> V,
        bool unloading_in_progress,
        bolt::VecCRef<> tau,
        bolt::VecCRef<> tau_max,
        const std::vector<bool>& is_loaded) const;

    void invalidate_clean_stance(bolt::VecCRef<6> V, bool halt, double theta_remain);

    void trigger_swing_group(
        int swing_candidate,
        bolt::VecCRef<6> V,
        double base_fwd,
        bolt::VecCRef<> tau0);

    void compute_tip_twists(
        bolt::VecCRef<6> V,
        bool halt,
        double theta_remain,
        double base_fwd,
        bolt::VecCRef<> tau0,
        const std::vector<bool>& at_z_min,
        double dz_ref);

    void integrate_state(
        bolt::VecCRef<6> V,
        double delta,
        bool halt,
        const std::vector<bool>& is_in_contact);

public:
    // Phase after which touchdown can end the swing phase
    static constexpr double kTouchdownPhaseThreshold = 0.5;

    // Threshold below which command velocity V is treated as zero
    static constexpr double kVelEps = 1e-6;

    // Tolerance for correlations and geometry
    static constexpr double kEps = 1e-9;

    enum class eError {
        InvalidGaitCorrelations,
    };

    static bolt::Result<TwistGait, eError> make(
        ShapingFunction a,
        ShapingFunction b,
        ShapingFunction c,
        bolt::MatCRef<> C,
        double tau_swing,
        double h_swing,
        double r_ws,
        const std::vector<bolt::SE3<>>& T0,
        bool touchdown_driven,
        double search_vel,
        double load_time,
        double unload_time,
        double t_corr_gain,
        double swing_asymmetry);

    int n_legs() const { return static_cast<int>(_self.T0.size()); }

    void reset();
    void step(
        bolt::VecCRef<6> V,
        double delta,
        const std::vector<bool>& is_in_contact,
        const std::vector<bool>& is_loaded,
        const std::vector<bool>& is_unloaded,
        const std::vector<bool>& at_z_min,
        double dz_ref = 0.0);

    const std::vector<bolt::SE3<>>& T_tip() const { return _self.T_tip; }

    // Returns false and keeps the previous matrix if new_G is invalid
    bool unsafe_set_gait_correlations(bolt::MatCRef<> new_G);

    // Returns Some(phase) during swing, None in stance or searching
    bolt::Option<double> phase(int leg_idx) const { return _self.phi[leg_idx]; }

    bool is_stance(int leg_idx) const { return !_self.phi[leg_idx].is_some() && !_self.is_searching[leg_idx]; }
    bool is_searching(int leg_idx) const { return _self.is_searching[leg_idx]; }
    bool is_unloading(int leg_idx) const { return _self.is_unloading[leg_idx]; }

    // True if any leg exhausted its recovery attempts
    bool is_z_limit_reached() const { return _self.z_limit_reached; }
};

} // namespace tgc

#endif // TGC_TWIST_GAIT_H_