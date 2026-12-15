#include "tgc/twist_gait.h"

#include "bolt/base/iterator.h"
#include "bolt/kinematics/screw.h"

#include <algorithm>

using namespace tgc;

std::tuple<double, double, double> Tau_TauMax_Tau0(
    bolt::VecCRef<6> V,
    bolt::VecCRef<3> p_tip,
    bolt::VecCRef<3> p0,
    double r_ws,
    double h_swing
) {
    constexpr double eps = 1e-9;
    bolt::Vec<3> d = p0 - p_tip;
    d.z() = 0;
    double tau, tau_max, tau0;
    if(V.isZero(eps)) {
        tau = d.norm();
        tau_max = 1;
        tau0 = 1;
    } else if(bolt::Angular(V).isZero(eps)) {
        double v_norm = bolt::Linear(V).norm();
        bolt::Vec<3> vn = bolt::Linear(V) / v_norm;

        tau = d.dot(vn)/v_norm;
        // Clamp radicand to zero if tip is outside the workspace cylinder
        double rad = std::max(0.0, r_ws*r_ws - d.cross(vn).squaredNorm());
        tau_max = sqrt(rad)/v_norm;
        tau0 = r_ws/v_norm;
    } else {
        bolt::Vec<3> v_c = bolt::Linear(V) - p0.cross(bolt::Angular(V));
        bolt::Vec<3> v_t = bolt::Linear(V) - p_tip.cross(bolt::Angular(V));
        double v_c_n = v_c.norm();
        double v_t_n = v_t.norm();
        double w = abs(bolt::Angular(V).z());

        // Guard against division by zero when rotation center coincides with p0 or p_tip
        if(w < eps || v_c_n < eps || v_t_n < eps) {
            return {0.0, 0.0, 1.0};
        }

        tau = copysign(
            acos_abxx(
                v_c_n/v_t_n/2 + v_t_n/v_c_n/2,
                d.squaredNorm()/v_c_n/v_t_n/2,
                w
            )/w,
            v_c.dot(d)
        );
        tau_max = acos_abxx(
            v_c_n/v_t_n/2 + v_t_n/v_c_n/2,
            (r_ws/v_c_n)*(r_ws/v_t_n)/2,
            w
        )/w;
        tau0 = acos_abxx(1, pow(r_ws/v_c_n, 2)/2, w)/w;
    } 
    return {tau, tau_max, tau0};
}

/* static */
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
    double search_vel
) {
    if(T0.empty()
        || C.rows() == 0
        || C.rows() != C.cols()
        || C.rows() != static_cast<Eigen::Index>(T0.size())
    ) return bolt::Err(eError::InvalidGaitCorrelations);

    double row_sum = C.row(0).sum();
    constexpr double kTol = 1e-9;

    if((C.rowwise().sum().array() - row_sum).abs().maxCoeff() > kTol
        || !C.isApprox(C.transpose(), kTol)
        || !C.unaryExpr([kTol](double c){ return -1.0 - kTol <= c && c <= 1.0 + kTol; }).all()
    ) return bolt::Err(eError::InvalidGaitCorrelations);

    double duty_factor = (T0.size() - row_sum)/(T0.size() + row_sum);

    std::vector<bolt::SE3<>> _T0(T0);
    std::vector<bolt::SE3<>> _T_tip(T0);
    std::vector<bolt::Option<double>> phi(T0.size());
    std::vector<bool> is_searching(T0.size(), false);

    std::vector<bolt::Vec<6>> V_tip(T0.size(), bolt::Vec<6>::Zero());

    return bolt::Ok(TwistGait(
        a,
        b,
        c,
        C.matrix(),
        tau_swing,
        h_swing,
        r_ws,
        _T0,
        touchdown_driven,
        search_vel,
        duty_factor,
        _T_tip,
        V_tip,
        phi,
        is_searching
    ));
}

void TwistGait::reset()
{
    // Reset tip transforms to initial transforms
    for(auto[tt, t0] : bolt::Zip(_self.T_tip, _self.T0)) {
        tt = t0;
    }

    // Reset swing state
    for(auto& p : _self.phi) {
        p = bolt::None;
    }

    // Reset searching state
    _self.is_searching.assign(nLegs(), false);

    // Reset tip twists
    for(auto& v : _self.V_tip) {
        v.setZero();
    }

    // Reset recovery reflex state
    _self.is_recovering.assign(nLegs(), false);
    _self.recovery_attempts.assign(nLegs(), 0);
    _self.T_recovery_target = _self.T0;
    _self.z_limit_reached = false;
}

void TwistGait::step(bolt::VecCRef<6> V, double delta, const std::vector<bool>& is_in_contact, const std::vector<bool>& is_loaded, const std::vector<bool>& at_z_limit, double dz_ref)
{
    // Handle transitions to stance -------------------------------------------
    if(_self.touchdown_driven) {
        for(int i = 0; i < nLegs(); ++i) {
            if(_self.phi[i].is_some() && _self.phi[i].get() > 0.5 && is_in_contact[i]) {
                _self.phi[i] = bolt::None;
                _self.is_searching[i] = false;
                _self.recovery_attempts[i] = 0;
            } else if(_self.is_searching[i] && is_in_contact[i]) {
                _self.is_searching[i] = false;
                _self.recovery_attempts[i] = 0;
            }

            // Finish recovery after the leg is loaded in stance
            if(_self.is_recovering[i] && !_self.phi[i].is_some() && !_self.is_searching[i] && is_loaded[i]) {
                _self.is_recovering[i] = false;
            }
        }
    }

    // Recovery reflex at z limit -------------------------------------------
    bool any_recovering = false;
    bool z_limit = false;
    for(int i = 0; i < nLegs(); ++i) {
        if(_self.is_searching[i] && at_z_limit[i]) {
            if(_self.recovery_attempts[i] < _self.max_recovery_attempts) {
                _self.recovery_attempts[i]++;
                _self.is_searching[i] = false;
                _self.is_recovering[i] = true;
                _self.phi[i] = bolt::Some(0.0);

                // Recovery reflex
                bolt::SE3<> target = _self.T0[i];
                if (_self.recovery_attempts[i] > 1) {
                    // Forward direction
                    bolt::Vec<3> v_dir = bolt::Linear(V) + bolt::Angular(V).cross(target.translation());
                    v_dir.z() = 0.0;

                    if (v_dir.norm() > 1e-6) {
                        v_dir.normalize();
                    } else {
                        v_dir = bolt::Vec<3>(1.0, 0.0, 0.0);
                    }

                    if (_self.recovery_attempts[i] == 2) {
                        // Second attempt: try near the front edge of the workspace
                        target.translation() += 0.9 * _self.r_ws * v_dir;
                    } else if (_self.recovery_attempts[i] == 3) {
                        // Third attempt: try near the rear edge of the workspace
                        target.translation() -= 0.9 * _self.r_ws * v_dir;
                    }
                }
                _self.T_recovery_target[i] = target;
            } else {
                z_limit = true;
            }
        }
        if(_self.is_recovering[i]) {
            any_recovering = true;
        }
    }
    _self.z_limit_reached = z_limit;

    const bool halt = any_recovering || _self.z_limit_reached;

    // Compute State -----------------------------------------------------------
    bolt::Vec<> tau(nLegs());
    bolt::Vec<> tau_max(nLegs());
    bolt::Vec<> tau0(nLegs());

    for(int i = 0; i < nLegs(); ++i) {
        std::tie(tau(i), tau_max(i), tau0(i)) =
            Tau_TauMax_Tau0(
                V,
                _self.T_tip[i].translation(),
                _self.T0[i].translation(),
                _self.r_ws,
                _self.h_swing
            );
    }

    // Initialize swing --------------------------------------------------------
    double theta_remain = kInfty;
    double theta_remain_candidate = kInfty;
    int swing_candidate = -1;
    for(int i = 0; i < nLegs(); ++i) {
        if(_self.phi[i].is_some()) continue;
        theta_remain = std::min(theta_remain, tau_max(i) - tau(i));
        if(_self.is_searching[i]) continue;
        bool can_swing = true;
        for(int j = 0; j < nLegs(); ++j) {
            if(_self.phi[j].is_some()
                && _self.phi[j].get() <= (1. - _self.C(i,j))/2.
            ) {
                can_swing = false;
            }

            if(_self.touchdown_driven && (_self.phi[j].is_some() || _self.is_searching[j] || !is_loaded[j])) {
                can_swing = false;
            }
        }
        can_swing = can_swing && (!V.isZero(0) || !tau.isZero(5e-2));

        can_swing = can_swing && (tau(i) > 0.0);

        if(can_swing && tau_max(i) - tau(i) < theta_remain_candidate) {
            theta_remain_candidate = tau_max(i) - tau(i);
            swing_candidate = i;
        }
    }
    if(swing_candidate >= 0 && !halt) {
        constexpr double kSyncTol = 1e-9;
        for(int i = 0; i < nLegs(); ++i) {
            if(_self.phi[i].is_some()) continue;

            const bool in_group = (i == swing_candidate) || std::abs(_self.C(i, swing_candidate) - 1.) <= kSyncTol;
            if(in_group) {
                 _self.phi[i] = bolt::Some(0.);
                 _self.is_searching[i] = false;
             }
        }
    }

    // Compute tip twists ------------------------------------------------------
    double scaled_tau_swing = fmin(_self.tau_swing, 2 * tau0.minCoeff() / _self.duty_factor);
    scaled_tau_swing = std::max(scaled_tau_swing, 1e-6);

    bolt::Vec<6> V_swing = _self.duty_factor * V;
    bolt::Vec<6> V_lift = {0,0,0, 0,0,_self.h_swing/scaled_tau_swing};
    for(int i = 0; i < nLegs(); ++i) {
        if(_self.phi[i].is_some()) {
            double& phi = _self.phi[i].get();

        if(_self.is_recovering[i]) {
                // Recovery swing
                bolt::Vec<6> V_lift_rec = {0, 0, 0, 0, 0, _self.h_swing / _self.tau_swing};
                bolt::SE3<> T_touchdown = bolt::se3_exp(_self.tau_swing * (_self.b.I(phi, 1.) * V_lift_rec)) * _self.T_tip[i];
                bolt::Vec<6> V_err = bolt::SE3_Ad(_self.T_tip[i], bolt::SE3_log(T_touchdown.inverse() * _self.T_recovery_target[i]));

                _self.V_tip[i] = _self.b(phi) * V_lift_rec + 2. * _self.c(phi) * V_err;
            } else {
                // Normal swing
                bolt::SE3<> T_target =  bolt::se3_exp(_self.duty_factor * scaled_tau_swing/2 * V) * _self.T0[i];
                bolt::SE3<> T_touchdown = bolt::se3_exp(scaled_tau_swing*((1. - phi) * V_swing - _self.a.I(phi, 1.) * (V + V_swing) + _self.b.I(phi, 1.) * V_lift )) * _self.T_tip[i];
                bolt::Vec<6> V_err = bolt::SE3_Ad(_self.T_tip[i], bolt::SE3_log(T_touchdown.inverse() * T_target));

                _self.V_tip[i] = V_swing - _self.a(phi) * (V + V_swing) + _self.b(phi) * V_lift + 2. * _self.c(phi) * V_err;
            }
        } else if (_self.is_searching[i]) {
            if (!halt && theta_remain > 0.) {
                _self.V_tip[i] = -V;
            } else {
                _self.V_tip[i].setZero();
            }

            // Descend in Z until z limit is reached
            if (!at_z_limit[i]) {
                _self.V_tip[i](5) = -_self.search_vel;
            }
        } else {
            // Stance: the tip moves against the body motion and follows the height rate
            if (!halt && theta_remain > 0.) {
                _self.V_tip[i] = -V;
            } else {
                _self.V_tip[i].setZero();
            }
            if (!halt) {
                _self.V_tip[i](5) = dz_ref;
            }
        }
    }
    // integrate state ---------------------------------------------------------
    for(int i = 0; i < nLegs(); ++i) {
        if(_self.phi[i].is_some()) {
            double dt_swing = _self.is_recovering[i] ? _self.tau_swing : scaled_tau_swing;
            dt_swing = std::max(dt_swing, 1e-6);
            _self.phi[i].get() += delta / dt_swing;
            if(_self.phi[i].get() >= 1.) {
                _self.phi[i] = bolt::None;
                if(_self.touchdown_driven) {
                    if(!is_in_contact[i]) {
                        _self.is_searching[i] = true;
                    } else {
                        _self.recovery_attempts[i] = 0;
                    }
                }
            }
        }

        _self.T_tip[i] = bolt::se3_exp(delta * _self.V_tip[i]) * _self.T_tip[i];
    }
}
