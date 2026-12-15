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
#ifndef TGC_TWIST_GAIT_H_
#define TGC_TWIST_GAIT_H_

#include <memory>
#include <vector>
#include <limits>

#include "bolt/eigen/dense.h"
#include "bolt/base/option.h"
#include "bolt/base/result.h"

#include "tgc/shaping_functions.h"
#include "tgc/math.h"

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

        double duty_factor;

        std::vector<bolt::SE3<>>          T_tip;
        std::vector<bolt::Vec<6>>         V_tip;
        std::vector<bolt::Option<double>> phi;
        std::vector<bool>                 is_searching;

        // Recovery reflex state
        int                      max_recovery_attempts = 3;
        std::vector<bool>        is_recovering;
        std::vector<int>         recovery_attempts;
        std::vector<bolt::SE3<>> T_recovery_target;
        bool                     z_limit_reached = false;
    } _self;           

    template<typename = void, typename... Args>
    explicit TwistGait(Args&&... args) : _self{std::forward<Args>(args)...} {
        reset();
    }
public:
    enum class eError {
        InvalidGaitCorrelations,
    };

    static bolt::Result<TwistGait, eError>
    make(
        ShapingFunction a,
        ShapingFunction b,
        ShapingFunction c,
        bolt::MatCRef<> C,
        double tau_swing,
        double h_swing,
        double r_ws,
        const std::vector<bolt::SE3<>>& T0,
        bool touchdown_driven,
        double search_vel
    );

    inline size_t nLegs() const { return _self.T0.size(); }

    void reset();
    void step(bolt::VecCRef<6> V, double delta, const std::vector<bool>& is_in_contact, const std::vector<bool>& is_loaded, const std::vector<bool>& at_z_limit, double dz_ref = 0.0);

    inline const std::vector<bolt::SE3<>>& T_tip() const {
        return _self.T_tip;
    }

    inline void unsafe_set_gait_correlations(bolt::MatCRef<> new_G) {
        double row_sum = new_G.row(0).sum();
        int n = new_G.cols();

        _self.duty_factor = (n - row_sum)/(n + row_sum);
        _self.C = new_G;
    }

    // Force a leg to be in the stance phase
    inline void force_stance(size_t leg_idx) {
        _self.phi[leg_idx] = bolt::None;
        _self.is_searching[leg_idx] = false;
        _self.is_recovering[leg_idx] = false;
        _self.recovery_attempts[leg_idx] = 0;
    }

    // Get the phase of a leg (None if in stance or searching, Some(phase) if in swing)
    inline bolt::Option<double> phase(size_t leg_idx) const {
        return _self.phi[leg_idx];
    }

    // Returns true if leg is in stance
    inline bool is_stance(size_t leg_idx) const {
        return !_self.phi[leg_idx].is_some() && !_self.is_searching[leg_idx];
    }

    // Returns true if leg is searching for ground
    inline bool is_searching(size_t leg_idx) const {
        return _self.is_searching[leg_idx];
    }

    // Returns true if a leg exhausted recovery attempts
    inline bool is_z_limit_reached() const {
        return _self.z_limit_reached;
    }
};

} // namespace tgc

#endif // TGC_TWIST_GAIT_H_
