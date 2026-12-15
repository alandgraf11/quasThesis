import numpy as np

IN_TO_M = 0.0254    # inch -> metre


class MassProps():
    # stage 3a: CoG (engine lever l_v) and inertia as smooth functions of the vehicle mass m
    # table: config['vehicle']['mass_table'] (sheet "Original LM - One Main Engine", J6:P13)
    # cubic polynomials in m: smooth everywhere, so IPOPT can differentiate them
    # (a piecewise-linear interpolation would have kinks at the table points)
    def __init__(self, config, deg=3):
        tab = config['vehicle']['mass_table']
        self.m_tab = np.array(tab['mass'], dtype=float)
        x_bar = np.array(tab['x_bar'], dtype=float)

        # l_v = engine pivot below the CoG: known at the first row (burn start),
        # then it grows by as much as the CoG moves up (X-bar in inches)
        self.lv_tab = tab['l_v0'] + (x_bar - x_bar[0]) * IN_TO_M
        self.J_tab = np.column_stack([tab['Ix'], tab['Iy'], tab['Iz']]).astype(float)   # quas axes

        self.m_ref = self.m_tab[0]              # fit in s = m / m_ref (~1) -> well conditioned
        s = self.m_tab / self.m_ref
        self.c_lv = np.polyfit(s, self.lv_tab, deg)
        self.c_J = [np.polyfit(s, self.J_tab[:, i], deg) for i in range(3)]

        # landing gear (14 Dec): footpad bottoms at the fixed LM station x_ground, the CoG moves up with X-bar
        # -> pads below the CoG by h(m) = (x_bar(m) - x_ground) in = l_v(m) + (gimbal plane -> pad bottoms).
        # Written through l_v(m), so both come from the same fit and stay consistent
        gear = config['vehicle'].get('gear')
        self.gear = gear is not None
        if self.gear:
            self.h_off = (x_bar[0] - gear['x_ground']) * IN_TO_M - tab['l_v0']   # gimbal plane above the pad bottoms [m] (2.06 m)
            self.r_pad = gear['r_pad'] * IN_TO_M                                  # pad centre from the thrust axis [m]

    def _poly(self, c, m):
        # Horner scheme; works for floats, numpy arrays and casadi symbols
        s = m / self.m_ref
        y = c[0]
        for ci in c[1:]:
            y = y * s + ci
        return y

    def l_v(self, m):
        # engine pivot below the CoG [m]
        return self._poly(self.c_lv, m)

    def h_pad(self, m):
        # footpad bottoms below the CoG along the body z axis [m] (gear only)
        return self.l_v(m) + self.h_off

    def J_diag(self, m):
        # [Ix, Iy, Iz] in quas axes [kg m^2]
        return [self._poly(c, m) for c in self.c_J]
    