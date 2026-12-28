#include "tgc/twist_gait.h"
#include "tgc/math.h"

#include "bolt/kinematics/screw.h"

#include <algorithm>
#include <cmath>
#include <tuple>

using namespace tgc;

namespace {

std::tuple<double, double, double> compute_tau_bounds(
    bolt::VecCRef<6> V,
    bolt::VecCRef<3> p_tip,
    bolt::VecCRef<3> p0,
    double r_ws)
{

    bolt::Vec<3> d = p0 - p_tip;
    d.z() = 0.0;

    if (V.isZero(TwistGait::kVelEps)) {
        return {d.norm(), 1.0, 1.0};
    }

    if (bolt::Angular(V).isZero(TwistGait::kEps)) {
        const double v_norm = bolt::Linear(V).norm();
        const bolt::Vec<3> vn = bolt::Linear(V) / v_norm;

        const double tau = d.dot(vn) / v_norm;
        const double rad = std::max(0.0, r_ws * r_ws - d.cross(vn).squaredNorm());
        const double tau_max = std::sqrt(rad) / v_norm;
        const double tau0 = r_ws / v_norm;
        return {tau, tau_max, tau0};
    }

    const bolt::Vec<3> v_c = bolt::Linear(V) - p0.cross(bolt::Angular(V));
    const bolt::Vec<3> v_t = bolt::Linear(V) - p_tip.cross(bolt::Angular(V));
    const double v_c_n = v_c.norm();
    const double v_t_n = v_t.norm();
    const double w = std::abs(bolt::Angular(V).z());

    // Rotation center at p0 - leg never has to step
    if (w < TwistGait::kEps || v_c_n < TwistGait::kEps) {
        return {0.0, kInfty, kInfty};
    }
    // Rotation center at current tip - tip does not move and cannot leave workspace
    if (v_t_n < TwistGait::kEps) {
        return {0.0, kInfty, acos_abxx(1.0, std::pow(r_ws / v_c_n, 2) / 2.0, w) / w};
    }

    const double tau = std::copysign(
        acos_abxx(
            v_c_n / v_t_n / 2.0 + v_t_n / v_c_n / 2.0,
            d.squaredNorm() / v_c_n / v_t_n / 2.0,
            w) / w,
        v_c.dot(d));
    const double tau_max = acos_abxx(
        v_c_n / v_t_n / 2.0 + v_t_n / v_c_n / 2.0,
        (r_ws / v_c_n) * (r_ws / v_t_n) / 2.0,
        w) / w;
    const double tau0 = acos_abxx(1.0, std::pow(r_ws / v_c_n, 2) / 2.0, w) / w;

    return {tau, tau_max, tau0};
}

} // namespace

bool TwistGait::is_valid_correlations(bolt::MatCRef<> C, size_t n_legs)
{
    const auto n = static_cast<Eigen::Index>(n_legs);

    if (n == 0 || C.rows() != n || C.cols() != n) return false;
    if (!C.array().isFinite().all()) return false;
    if ((C.array().abs() > 1.0 + kEps).any()) return false;
    if ((C.diagonal().array() - 1.0).abs().maxCoeff() > kEps) return false;
    if (!C.isApprox(C.transpose(), kEps)) return false;

    const double row_sum = C.row(0).sum();
    if ((C.rowwise().sum().array() - row_sum).abs().maxCoeff() > kEps) return false;

    return row_sum < static_cast<double>(n) - kEps;
}

bool TwistGait::unsafe_set_gait_correlations(bolt::MatCRef<> new_G)
{
    if (!is_valid_correlations(new_G, n_legs())) return false;

    const double n = static_cast<double>(n_legs());
    const double row_sum = new_G.row(0).sum();

    _self.duty_factor = (n - row_sum) / (n + row_sum);
    _self.C = new_G;
    _self.clean_stance.assign(n_legs(), false);
    return true;
}

bolt::Result<TwistGait, TwistGait::eError> TwistGait::make(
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
    double swing_asymmetry)
{
    if (!is_valid_correlations(C, T0.size())) {
        return bolt::Err(eError::InvalidGaitCorrelations);
    }

    const double n = static_cast<double>(T0.size());
    const double row_sum = C.row(0).sum();
    const double duty_factor = (n - row_sum) / (n + row_sum);

    return bolt::Ok(TwistGait(
        a,
        b,
        c,
        C.matrix(),
        tau_swing,
        h_swing,
        r_ws,
        T0,
        touchdown_driven,
        search_vel,
        load_time,
        unload_time,
        t_corr_gain,
        swing_asymmetry,
        duty_factor));
}

void TwistGait::reset()
{
    const int n = n_legs();

    _self.T_tip = _self.T0;
    _self.phi.assign(n, bolt::None);
    _self.is_searching.assign(n, false);
    _self.is_unloading.assign(n, false);
    _self.V_tip.assign(n, bolt::Vec<6>::Zero());

    _self.is_recovering.assign(n, false);
    _self.recovery_attempts.assign(n, 0);
    _self.T_recovery_target = _self.T0;
    _self.z_limit_reached = false;

    _self.t_corr.assign(n, 0.0);
    _self.p_touchdown.resize(n);
    for (int i = 0; i < n; ++i) {
        _self.p_touchdown[i] = _self.T0[i].translation();
    }
    _self.V_touchdown.assign(n, bolt::Vec<6>::Zero());
    _self.clean_stance.assign(n, false);

    _self.tau.setZero(n);
    _self.tau_max.setZero(n);
    _self.tau0.setZero(n);
}

void TwistGait::record_touchdown(int leg_idx, bolt::VecCRef<6> V, bool halted)
{
    _self.recovery_attempts[leg_idx] = 0;
    // Record touchdown pose and velocity for stance centering feedback
    if (!_self.is_recovering[leg_idx] && !halted && !V.isZero(kVelEps)) {
        _self.p_touchdown[leg_idx] = _self.T_tip[leg_idx].translation();
        _self.V_touchdown[leg_idx] = V;
        _self.clean_stance[leg_idx] = true;
    } else {
        _self.clean_stance[leg_idx] = false;
    }
}

void TwistGait::handle_touchdown_transitions(
    bolt::VecCRef<6> V,
    const std::vector<bool>& is_in_contact,
    const std::vector<bool>& is_loaded)
{
    if (!_self.touchdown_driven) return;

    for (int i = 0; i < n_legs(); ++i) {
        const bool swing_td = _self.phi[i].is_some() && _self.phi[i].get() > kTouchdownPhaseThreshold;
        if ((swing_td || _self.is_searching[i]) && is_in_contact[i]) {
            _self.phi[i] = bolt::None;
            _self.is_searching[i] = false;
            record_touchdown(i, V, false);
        }

        // Finish recovery after the leg is in stance and loaded
        if (_self.is_recovering[i] && !_self.phi[i].is_some() && !_self.is_searching[i] && is_loaded[i]) {
            _self.is_recovering[i] = false;
        }
    }
}

bool TwistGait::update_recovery_reflex(bolt::VecCRef<6> V, const std::vector<bool>& at_z_min)
{
    bool any_recovering = false;
    bool z_limit = false;

    for (int i = 0; i < n_legs(); ++i) {
        // Trigger recovery if searching leg hits Z limit without finding ground
        if (_self.is_searching[i] && at_z_min[i]) {
            if (_self.recovery_attempts[i] < _self.max_recovery_attempts) {
                _self.recovery_attempts[i]++;
                _self.is_searching[i] = false;
                _self.is_recovering[i] = true;
                _self.phi[i] = bolt::Some(0.0);

                // 1 - nominal foothold
                // 2 - front workspace edge
                // 3 - rear workspace edge
                bolt::SE3<> target = _self.T0[i];
                if (_self.recovery_attempts[i] > 1) {
                    bolt::Vec<3> v_dir = bolt::Linear(V) + bolt::Angular(V).cross(target.translation());
                    v_dir.z() = 0.0;

                    if (v_dir.norm() > 1e-6) {
                        v_dir.normalize();
                    } else {
                        v_dir = bolt::Vec<3>(1.0, 0.0, 0.0);
                    }

                    const double sign = (_self.recovery_attempts[i] == 2) ? 1.0 : -1.0;
                    target.translation() += sign * 0.85 * _self.r_ws * v_dir;
                }
                _self.T_recovery_target[i] = target;
            } else {
                z_limit = true;
            }
        }
        if (_self.is_recovering[i]) {
            any_recovering = true;
        }
    }

    _self.z_limit_reached = z_limit;
    return any_recovering || _self.z_limit_reached;
}

void TwistGait::start_leg_swing(int leg_idx, bolt::VecCRef<6> V, double base_fwd, double tau0_i)
{
    // Stance centering feedback - shift next foothold timing so stance midpoint stays near T0
    if (_self.touchdown_driven && _self.clean_stance[leg_idx]) {
        bolt::Vec<3> v = bolt::Linear(V) + bolt::Angular(V).cross(_self.T0[leg_idx].translation());
        bolt::Vec<3> m = 0.5 * (_self.p_touchdown[leg_idx] + _self.T_tip[leg_idx].translation()) - _self.T0[leg_idx].translation();
        v.z() = 0.0;
        m.z() = 0.0;

        const double v_sq = v.squaredNorm();
        if (v_sq > 1e-4) {
            const double t_min = -base_fwd;
            const double t_max = std::max(t_min, tau0_i - base_fwd);
            _self.t_corr[leg_idx] = std::clamp(
                _self.t_corr[leg_idx] - _self.t_corr_gain * m.dot(v) / v_sq,
                t_min,
                t_max);
        }
    }

    _self.clean_stance[leg_idx] = false;
    _self.phi[leg_idx] = bolt::Some(0.0);
    _self.is_unloading[leg_idx] = false;
}

bool TwistGait::update_unloading_transitions(
    bolt::VecCRef<6> V,
    bool halt,
    double base_fwd,
    bolt::VecCRef<> tau0,
    const std::vector<bool>& is_unloaded)
{
    if (halt) {
        _self.is_unloading.assign(n_legs(), false);
        return false;
    }

    bool any_unloading = false;
    bool all_unloading_ready = true;
    for (int i = 0; i < n_legs(); ++i) {
        if (_self.is_unloading[i]) {
            any_unloading = true;
            if (!is_unloaded[i]) {
                all_unloading_ready = false;
            }
        }
    }

    if (any_unloading && all_unloading_ready) {
        for (int i = 0; i < n_legs(); ++i) {
            if (_self.is_unloading[i]) {
                start_leg_swing(i, V, base_fwd, tau0(i));
            }
        }
        return false;
    }

    return any_unloading;
}

std::pair<int, double> TwistGait::find_swing_candidate(
    bolt::VecCRef<6> V,
    bool unloading_in_progress,
    bolt::VecCRef<> tau,
    bolt::VecCRef<> tau_max,
    const std::vector<bool>& is_loaded) const
{
    double theta_remain = kInfty;
    double theta_remain_candidate = kInfty;
    int swing_candidate = -1;
    const bool want_step = !V.isZero(kVelEps) || !tau.isZero(5e-2);

    for (int i = 0; i < n_legs(); ++i) {
        if (_self.phi[i].is_some()) continue;
        theta_remain = std::min(theta_remain, tau_max(i) - tau(i));

        if (unloading_in_progress || !want_step || _self.is_searching[i]) continue;
        if (_self.touchdown_driven && !is_loaded[i]) continue;

        bool can_swing = true;
        for (int j = 0; j < n_legs() && can_swing; ++j) {
            if (j == i) continue;

            const bool same_group = std::abs(_self.C(i, j) - 1.0) <= kEps;
            const bool no_overlap = _self.C(i, j) <= -1.0 + kEps;

            if (same_group) {
                // Do not retrigger the same group until all its legs finished swinging, searching and loading
                if (_self.phi[j].is_some()
                    || (_self.touchdown_driven && (_self.is_searching[j] || !is_loaded[j]))) {
                    can_swing = false;
                }
            } else {
                if (_self.phi[j].is_some() && _self.phi[j].get() <= (1.0 - _self.C(i, j)) / 2.0) {
                    can_swing = false;
                }
                if (_self.touchdown_driven && no_overlap && (_self.is_searching[j] || !is_loaded[j])) {
                    can_swing = false;
                }
            }
        }

        if (can_swing && tau_max(i) - tau(i) < theta_remain_candidate) {
            theta_remain_candidate = tau_max(i) - tau(i);
            swing_candidate = i;
        }
    }

    return {swing_candidate, theta_remain};
}

void TwistGait::invalidate_clean_stance(bolt::VecCRef<6> V, bool halt, double theta_remain)
{
    // Discard stance centering sample if motion halted, velocity changed significantly or workspace limit hit
    for (int i = 0; i < n_legs(); ++i) {
        if (!_self.phi[i].is_some() && !_self.is_searching[i] && _self.clean_stance[i]) {
            const bool v_changed = (V - _self.V_touchdown[i]).norm() > 0.2 * _self.V_touchdown[i].norm() + 1e-3;
            if (halt || V.isZero(kVelEps) || theta_remain <= 0.0 || v_changed) {
                _self.clean_stance[i] = false;
            }
        }
    }
}

void TwistGait::trigger_swing_group(
    int swing_candidate,
    bolt::VecCRef<6> V,
    double base_fwd,
    bolt::VecCRef<> tau0)
{
    const bool use_unloading = _self.touchdown_driven && (_self.unload_time > 0.0);

    for (int i = 0; i < n_legs(); ++i) {
        if (_self.phi[i].is_some() || _self.is_unloading[i]) continue;

        const bool in_group = (i == swing_candidate) || std::abs(_self.C(i, swing_candidate) - 1.0) <= kEps;
        if (in_group) {
            if (use_unloading) {
                _self.is_unloading[i] = true;
            } else {
                start_leg_swing(i, V, base_fwd, tau0(i));
            }
        }
    }
}

void TwistGait::compute_tip_twists(
    bolt::VecCRef<6> V,
    bool halt,
    double theta_remain,
    double base_fwd,
    bolt::VecCRef<> tau0,
    const std::vector<bool>& at_z_min,
    double dz_ref)
{
    const bolt::Vec<6> V_swing = _self.duty_factor * V;
    const bolt::Vec<6> V_lift = {0.0, 0.0, 0.0, 0.0, 0.0, _self.h_swing / _self.tau_swing};
    const bolt::Vec<6> V_search = _self.touchdown_driven ? bolt::Vec<6>{0.0, 0.0, 0.0, 0.0, 0.0, _self.search_vel} : bolt::Vec<6>::Zero();

    for (int i = 0; i < n_legs(); ++i) {
        if (_self.phi[i].is_some()) {
            const double phi = _self.phi[i].get();

            if (_self.is_recovering[i]) {
                const bolt::SE3<> T_touchdown = bolt::se3_exp(_self.tau_swing * (_self.b.I(phi, 1.0) * V_lift)) * _self.T_tip[i];
                const bolt::Vec<6> V_err = bolt::SE3_Ad(_self.T_tip[i], bolt::SE3_log(T_touchdown.inverse() * _self.T_recovery_target[i]));

                _self.V_tip[i] = _self.b(phi) * V_lift + 2.0 * _self.c(phi) * V_err;
            } else {
                const double t_fwd = std::clamp(base_fwd + _self.t_corr[i], 0.0, tau0(i));

                // Time warping for Z axis
                const double k = _self.swing_asymmetry;
                const double u = (1.0 + k) * phi - k * phi * phi;
                const double du = 1.0 + k - 2.0 * k * phi;

                // Match velocity to search_vel at touchdown
                const double search_term = 2.0 * phi - 3.0 * phi * phi;
                const double search_int = phi * phi * phi - phi * phi;

                const bolt::SE3<> T_target = bolt::se3_exp(t_fwd * V) * _self.T0[i];
                const bolt::SE3<> T_touchdown = bolt::se3_exp(
                    _self.tau_swing * (
                        (1.0 - phi) * V_swing
                        - _self.a.I(phi, 1.0) * (V + V_swing)
                        + _self.b.I(u, 1.0) * V_lift
                        + search_int * V_search
                    )) * _self.T_tip[i];
                const bolt::Vec<6> V_err =
                    bolt::SE3_Ad(_self.T_tip[i], bolt::SE3_log(T_touchdown.inverse() * T_target));

                _self.V_tip[i] = V_swing
                    - _self.a(phi) * (V + V_swing)
                    + du * _self.b(u) * V_lift
                    + search_term * V_search
                    + 2.0 * _self.c(phi) * V_err;
            }
        } else {
            if (!halt && theta_remain > 0.0) {
                _self.V_tip[i] = -V;
            } else {
                _self.V_tip[i].setZero();
            }

            if (_self.is_searching[i]) {
                if (!at_z_min[i]) {
                    _self.V_tip[i](5) = -_self.search_vel;
                }
            } else if (!halt) {
                _self.V_tip[i](5) = dz_ref;
            }
        }
    }
}

void TwistGait::integrate_state(
    bolt::VecCRef<6> V,
    double delta,
    bool halt,
    const std::vector<bool>& is_in_contact)
{
    for (int i = 0; i < n_legs(); ++i) {
        if (_self.phi[i].is_some()) {
            const double dt_swing = std::max(_self.tau_swing, 1e-6);
            _self.phi[i].get() += delta / dt_swing;
            if (_self.phi[i].get() >= 1.0) {
                _self.phi[i] = bolt::None;
                if (_self.touchdown_driven) {
                    if (!is_in_contact[i]) {
                        _self.is_searching[i] = true;
                        _self.clean_stance[i] = false;
                    } else {
                        record_touchdown(i, V, halt);
                    }
                }
            }
        }

        _self.T_tip[i] = bolt::se3_exp(delta * _self.V_tip[i]) * _self.T_tip[i];
    }
}

void TwistGait::step(
    bolt::VecCRef<6> V,
    double delta,
    const std::vector<bool>& is_in_contact,
    const std::vector<bool>& is_loaded,
    const std::vector<bool>& is_unloaded,
    const std::vector<bool>& at_z_min,
    double dz_ref)
{
    handle_touchdown_transitions(V, is_in_contact, is_loaded);
    const bool halt = update_recovery_reflex(V, at_z_min);

    for (int i = 0; i < n_legs(); ++i) {
        std::tie(_self.tau(i), _self.tau_max(i), _self.tau0(i)) =
            compute_tau_bounds(V, _self.T_tip[i].translation(), _self.T0[i].translation(), _self.r_ws);
    }

    const double transition_margin = _self.touchdown_driven ? ((1.0 + _self.duty_factor) * (_self.load_time + _self.unload_time)) : 0.0;
    const double base_fwd = 0.5 * (_self.duty_factor * _self.tau_swing + transition_margin);

    const bool unloading_in_progress = update_unloading_transitions(V, halt, base_fwd, _self.tau0, is_unloaded);
    const auto [swing_candidate, theta_remain] = find_swing_candidate(V, unloading_in_progress, _self.tau, _self.tau_max, is_loaded);

    invalidate_clean_stance(V, halt, theta_remain);
    if (swing_candidate >= 0 && !halt) {
        trigger_swing_group(swing_candidate, V, base_fwd, _self.tau0);
    }

    compute_tip_twists(V, halt, theta_remain, base_fwd, _self.tau0, at_z_min, dz_ref);
    integrate_state(V, delta, halt, is_in_contact);
}