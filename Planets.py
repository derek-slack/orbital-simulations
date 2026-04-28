import numpy as np

class Body():
    def __init__(self,name,m,r,x,plot_str):
        self.name = name
        self.m = m
        self.r = r
        self.x = x
        self.G = 6.673e-11  # m3.kg-1.s-2
        self.mu = m*self.G
        self.plot_str = plot_str
        self.stage = 0

    # def check_conditions(self, t, all_bodys):
    #     conditions = self.Trajectory['Conditions']
    #     if conditions['Type'] == 'Position':
    #         omega_maneuver = self.Trajectory['Location']
    #         for j, B in enumerate(all_bodys):
    #             if B.name == self.Trajectory['Reference_Frame']:
    #                 if omega_maneuver > omega_old[j, i] and omega_maneuver < omega_new[j, i]:
    #                     if abs(omega_new[j, i] - omega_maneuver) > man_tol:
    #                         dt = dt * 0.5
    #                         dt_manuever = True
    #                         stop = False
    #                     else:
    #                         stop = True
    #     return False
    def trajectory_change(self, all_bodys,xs,i):
        for j, planet in enumerate(all_bodys):
            if planet.name == self.Trajectory[self.stage]['Reference_Frame']:
                V_tan_unit = (xs[(i*2+1):(i*2+1)+2][0] - xs[(j*2+1):(j*2+1)+2][0])/np.linalg.norm(xs[(i*2+1):(i*2+1)+2][0] - xs[(j*2+1):(j*2+1)+2][0])
                self.x[1,:] = (xs[(i*2+1):(i*2+1)+2][0] + self.Trajectory[self.stage]['Result']*V_tan_unit)
    def x_to_omega(self, x):

        omega = np.arctan2((x[0:-1:2][:, 1].reshape(1, -1) - x[0:-1:2][:, 1].reshape(-1, 1))/np.linalg.norm(x[0:-1:2][:, 1].reshape(1, -1) - x[0:-1:2][:, 1].reshape(-1, 1)),
                           (x[0:-1:2][:, 0].reshape(1, -1) - x[0:-1:2][:, 0].reshape(-1, 1))/np.linalg.norm(x[0:-1:2][:, 1].reshape(1, -1) - x[0:-1:2][:, 1].reshape(-1, 1)))

        return omega

    def x_to_e(self,x, x_ref, body_mu):
        r = x[0,:] - x_ref[0,:]
        v = x[1,:] - x_ref[1,:]

        r3 = np.concatenate([r, [0]])
        v3 = np.concatenate([v, [0]])
        h = np.cross(r3,v3)

        eps = (np.linalg.norm(v3)**2)/2 - body_mu/r3

        e_vec = np.cross(v3,h)/body_mu - r3/np.linalg.norm(r3)

        e = np.linalg.norm(e_vec)

        return e, e_vec

    def e_to_nu(self,x,x_ref,e_vec):
        r = x[0, :] - x_ref[0, :]
        v = x[1, :] - x_ref[1, :]

        r3 = np.concatenate([r, [0]])
        v3 = np.concatenate([v, [0]])

        rdv = np.dot(r3,v3)

        if rdv>0:
            nu = np.arccos(np.dot(e_vec,r3)/(np.linalg.norm(e_vec)*np.linalg.norm(r3)))
        elif rdv < 0:
            nu = - np.arccos(np.dot(e_vec, r3) / (np.linalg.norm(e_vec) * np.linalg.norm(r3)))

        return nu

    def add_Trajectory(self,Trajectory_dict_list):
        self.Trajectory = Trajectory_dict_list