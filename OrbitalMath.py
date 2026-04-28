import numpy as np
import matplotlib
matplotlib.use('Qtagg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation

class Orbits():
    def __init__(self,bodys):
        self.G = 6.673e-11 # m3.kg-1.s-2

        self.all_bodys = bodys

    def three_body(self, p1, x, px, p2):
        F = -self.G*(p1.m)*(p2.m)/(np.linalg.norm(x[0]-px[0])**2)
        F_vec = F*(x[0]-px[0])/np.linalg.norm(x[0]-px[0])
        return F_vec

    def net_a(self,p1, x, k):
        net_F = np.array([0.,0.])

        for i, planet in enumerate(self.all_bodys):
            if planet is not p1:
                f = self.three_body(p1, x[(k*2):(k*2)+2], x[(i*2):(i*2)+2], planet)
                # print(f"Force on {p1.name} from {planet.name}: {f}")
                net_F += f
        return net_F/p1.m

    def solve_x_dot(self,x,T):
        x_dot = np.zeros(x.shape)

        for j in range(len(x_dot)):
            if j % 2 == 1:
                i = int((j-1)/2)
                x_dot[j] = self.net_a(self.all_bodys[i], x, i) #+ T[i]*(x[1]/np.linalg.norm(x[1])) / self.all_bodys[i].m
            else:
                x_dot[j] = x[j+1]
        return x_dot

    def rk4(self,x,dt,T):
        k1 = dt*self.solve_x_dot(x,T)
        k2 = dt*self.solve_x_dot(x+0.5*k1, T)
        k3 = dt * self.solve_x_dot(x + 0.5 * k2, T)
        k4 = dt * self.solve_x_dot(x + k3, T)

        x_new = x + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x_new

    def rk45(self, x, dt, T, dt_maneuver, x_all):
        stop = False
        perform_maneuver = False

        k1 = dt * self.solve_x_dot(x, T)
        k2 = dt * self.solve_x_dot(x + (1/5)*k1, T)
        k3 = dt * self.solve_x_dot(x + (3 / 40) * k1 +  (9 / 40) * k2, T)
        k4 = dt * self.solve_x_dot(x + (44 / 45) * k1 - (56 / 15) * k2 + (32/9)*k3, T)
        k5 = dt * self.solve_x_dot(x + (19372 / 6561) * k1 - (25360 / 2187) * k2 + (64448 / 6561) * k3 - (212/729)*k4, T)
        k6 = dt * self.solve_x_dot(x + (9017 / 3168) * k1 - (355 / 33) * k2 + (46732 / 5247) * k3 + (49 / 176) * k4 - (5103 / 18656) * k5, T)

        x_new_5 = x + (35 / 384) * k1 - 0 * k2 + (500 / 1113) * k3 + (125 / 192) * k4 - (2187 / 6784) * k5 + (11/84)*k6

        k7 = dt * self.solve_x_dot(x_new_5, T)

        e_coeffs = [35 / 384 - 5179 / 57600, 0, 500 / 1113 - 7571 / 16695, 125 / 192 - 393 / 640,
                    -2187 / 6784 + 92097 / 339200, 11 / 84 - 187 / 2100, -1 / 40]

        error_vec = (e_coeffs[0] * k1 + e_coeffs[2] * k3 + e_coeffs[3] * k4 + e_coeffs[4] * k5 + e_coeffs[5] * k6 +
                     e_coeffs[6] * k7)
        scalar_error = np.linalg.norm(error_vec)
        a = (dt*self.e_max/(2*scalar_error))**(1/5)

        if a > 1:
            dt = dt
            stop = True

        if not dt_maneuver:
            if 0.9*a < 0.5:
                dt = 0.5*dt
            elif 0.9*a > 2:
                dt = 2*dt
            else:
                dt = 0.9*a*dt

            if dt < self.dt_min:
                dt = self.dt_min
                stop = True
            if dt > self.dt_max:
                dt = self.dt_max
                stop = True


        omega_old = self.x_to_omega(x)
        omega_new = self.x_to_omega(x_new_5)
        man_tol = 1e-12
        for i, planet in enumerate(self.all_bodys):
            if hasattr(planet, 'Trajectory'):
                if planet.stage <= len(planet.Trajectory) - 1:
                    if planet.Trajectory[planet.stage]['Check'] == 'angle':
                        omega_maneuver = planet.Trajectory[planet.stage]['Location']
                        for j, B in enumerate(self.all_bodys):
                            if B.name == planet.Trajectory[planet.stage]['Reference_Frame']:

                                if omega_old[j,i] < omega_maneuver < omega_new[j,i]:
                                    dt_maneuver = True
                                    if abs(omega_new[j,i]-omega_maneuver) > man_tol:
                                        dt = dt * 0.5
                                        stop = False
                                    else:
                                        stop = True
                    elif planet.Trajectory[planet.stage]['Check'] == 'distance':
                        r_maneuver = planet.Trajectory[planet.stage]['Location']
                        for j, B in enumerate(self.all_bodys):
                            if B.name == planet.Trajectory[planet.stage]['Reference_Frame']:
                                r_current = np.linalg.norm(x[(i*2),:] - x[(j*2),:])-r_maneuver
                                r_new = np.linalg.norm(x_new_5[(i*2),:] - x_new_5[(j*2),:])-r_maneuver
                                if r_new < 0 < r_current :
                                    dt_maneuver = True
                                    if abs(r_new - r_maneuver) > 10:
                                        dt = dt * 0.5
                                        stop = False
                                    else:
                                        stop = True
                    elif planet.Trajectory[planet.stage]['Check'] == 'apoapsis':
                        for j, B in enumerate(self.all_bodys):
                            if B.name == planet.Trajectory[planet.stage]['Reference_Frame']:
                                x_old = x_all[-2]
                                r_old = np.linalg.norm(x_old[(i * 2), :] - x_old[(j * 2), :])
                                r_current = np.linalg.norm(x[(i * 2), :] - x[(j * 2), :])
                                r_new = np.linalg.norm(x_new_5[(i * 2), :] - x_new_5[(j * 2), :])
                                if r_new < r_current and r_current>r_old:
                                    dt_maneuver = True
                                    if (r_current - r_new) > 1e-7:  # Use a small tolerance
                                        dt = dt * 0.5
                                        stop = False
                                    else:
                                        stop = True
                    elif planet.Trajectory[planet.stage]['Check'] == 'true_anomaly':
                        for j, B in enumerate(self.all_bodys):
                            if B.name == planet.Trajectory[planet.stage]['Reference_Frame']:
                                nu_maneuver = planet.Trajectory[planet.stage]['Location']
                                e, e_vec = planet.x_to_e(x[(i * 2):(i * 2) + 2, :],
                                                                         x[(j * 2):(j * 2) + 2, :], B.mu)
                                nu_old = planet.e_to_nu(x[(i * 2):(i * 2) + 2, :],
                                                            x[(j * 2):(j * 2) + 2, :],
                                                            e_vec) - nu_maneuver

                                e_current, e_vec_current = planet.x_to_e(x_new_5[(i * 2):(i * 2) + 2, :],
                                                         x_new_5[(j * 2):(j * 2) + 2, :], B.mu)
                                nu_current = planet.e_to_nu(x_new_5[(i * 2):(i * 2) + 2, :], x_new_5[(j * 2):(j * 2) + 2, :],
                                                    e_vec_current) - nu_maneuver
                                if nu_old < 0 < nu_current or nu_current<0<nu_old:
                                    dt_maneuver = True
                                    if (nu_current - nu_maneuver) > 1e-7:  # Use a small tolerance
                                        dt = dt * 0.5
                                        stop = False
                                    else:
                                        stop = True



        if dt_maneuver and stop:
            dt_maneuver = False
            perform_maneuver = True

        return x_new_5, dt, stop, dt_maneuver, perform_maneuver

    def run_sim(self,t, dt):
        n = int((t[1]-t[0])/dt)
        ts = np.linspace(t[0],t[1],n)
        x_all = []
        xs = np.zeros([int(len(self.all_bodys)*2),2])
        T = np.zeros([len(self.all_bodys),2])
        ti = t[0]
        t_vec = [ti]

        i=0
        manuever = False
        burned = False
        self.burn_location = []
        while ti < t[1]:
            stop = False
            dt_manuever = False
            for j, planet in enumerate(self.all_bodys):

                if hasattr(planet, 'Trajectory'):

                    if manuever:
                        x_now = x_all[-1]
                        print(planet.x)
                        planet.trajectory_change(self.all_bodys,x_now,j)
                        print(planet.x)
                        self.burn_location.append(planet.x)
                        planet.stage += 1
                        manuever = False

                xs[j * 2:(j * 2) + 2, :] = planet.x
            x_all.append(xs.copy())
            while not stop:
                x_new, dt, stop, dt_manuever, perform_manuever = self.rk45(xs,dt,T, dt_manuever, x_all)
                if perform_manuever:
                    manuever = True
                print(dt)
            ti += dt
            t_vec.append(ti)

            for j, planet in enumerate(self.all_bodys):
                planet.x = x_new[j * 2:(j * 2) + 2]
            i=i+1
        x_all.append(x_new)
        return t_vec, x_all

    def orbit_period(self,satellite, planet):
        r = np.linalg.norm(satellite.x[0] - planet.x[0])

        v_sat = np.linalg.norm(satellite.x[1] - planet.x[1])

        mu = planet.m*self.G

        eps = (v_sat**2)/2 - mu/r

        a = -mu/(2*eps)

        T = 2*np.pi*np.sqrt((a**3)/mu)
        print(f"Satellite {satellite.name} has period {T} about {planet.name}")
        if np.isnan(T):
            T = np.inf
        return T

    def plot(self, Bodys, x_all, ref_body, x_lim, y_lim, elim, trail_length=50):
        plt.ion()
        fig, ax = plt.subplots()
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_aspect('equal')

        moon_index = None
        moon_patch = None

        # 1. Initialize permanent objects once
        lines = []
        full_trails = []  # To handle the 'k-' lines
        for i, p in enumerate(Bodys):
            if p.name == 'Moon':  # Or whatever your moon body is named
                moon_index = i
                # Initialize the Moon patch at a placeholder position
                moon_patch = mpatches.Circle([0, 0], radius=1737e3 , color='gray', zorder=5)
                ax.add_patch(moon_patch)

            if p.name == elim:
                lines.append(None)
                full_trails.append(None)
            else:
                # Main body line
                line, = ax.plot([], [], p.plot_str + '-',markersize=2, label=p.name, alpha=0.6,)
                lines.append(line)
                # Full trail line (replaces the repeated plt.plot call)
                f_trail, = ax.plot([], [], 'k-', zorder=0)
                full_trails.append(f_trail)

        # Add the Earth patch once, outside the loop
        earth_patch = mpatches.Circle([0, 0], self.r_earth)
        ax.add_patch(earth_patch)

        ax.legend()

        for k in range(x_all.shape[1]):
            if k>0:
                j = k
                for i, p in enumerate(Bodys):
                    if p.name != elim and lines[i] is not None:
                        start = max(0, j - trail_length)

                        # Calculate coordinates
                        x_t = x_all[(i * 2), start:j + 1] - ref_body[0, start:j + 1]
                        y_t = x_all[(i * 2) + 1, start:j + 1] - ref_body[1, start:j + 1]

                        x_f = x_all[(i * 2), 1:j + 1] - ref_body[0, 1:j + 1]
                        y_f = x_all[(i * 2) + 1, 1:j + 1] - ref_body[1, 1:j + 1]

                        # 2. UPDATE existing data instead of plotting new lines
                        lines[i].set_data(x_t, y_t)
                        full_trails[i].set_data(x_f, y_f)

                        current_x = x_t[-1]
                        current_y = y_t[-1]

                        # Update the Moon Patch if this is the moon body
                        if i == moon_index and moon_patch is not None:
                            moon_patch.center = (current_x, current_y)

                    ax.set_title(f"Step {j}")
                    plt.draw()
                    plt.pause(0.01)

    def add_trajectory(self,Trajectory_dict_list):
        for T in Trajectory_dict_list:
            for B in self.all_bodys:
                if T['Name'] == B.name:
                    B.Trajectory = T

    def x_to_omega(self,x):
        pos_rel_mat = (x[0:-1:2][:,1].reshape(1,-1)-x[0:-1:2][:,1].reshape(-1,1))/(x[0:-1:2][:,0].reshape(1,-1)-x[0:-1:2][:,0].reshape(-1,1))
        omega= np.arctan2(x[0:-1:2][:,1].reshape(1,-1)-x[0:-1:2][:,1].reshape(-1,1),(x[0:-1:2][:,0].reshape(1,-1)-x[0:-1:2][:,0].reshape(-1,1)))
        print(f'W = {omega[1,3]}')
        return omega



    def mypause(self,interval):
        backend = plt.rcParams['backend']
        if backend in matplotlib.rcsetup.interactive_bk:
            figManager = matplotlib._pylab_helpers.Gcf.get_active()
            if figManager is not None:
                canvas = figManager.canvas
                if canvas.figure.stale:
                    canvas.draw()
                canvas.start_event_loop(interval)
                return

    def plot_animate(self, Bodys, x_all, ref_body, x_lim, y_lim, elim, trail_length=50):
        # plt.ion() is removed because FuncAnimation handles the drawing loop
        fig, ax = plt.subplots()
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_aspect('equal')

        moon_index = None
        moon_patch = None

        # 1. Initialize permanent objects once
        lines = []
        full_trails = []
        for i, p in enumerate(Bodys):
            if p.name == 'Moon':
                moon_index = i
                moon_patch = mpatches.Circle([0, 0], radius=1737e3, color='gray', zorder=5)
                ax.add_patch(moon_patch)

            if p.name == elim:
                lines.append(None)
                full_trails.append(None)
            else:
                line, = ax.plot([], [], p.plot_str + '-', markersize=2, label=p.name, alpha=0.6)
                lines.append(line)
                f_trail, = ax.plot([], [], 'k-', zorder=0)
                full_trails.append(f_trail)

        earth_patch = mpatches.Circle([0, 0], self.r_earth)
        ax.add_patch(earth_patch)

        # Create an empty line that only draws red dots ('ro')
        burn_scatter, = ax.plot([], [], 'ro', markersize=100, zorder=6, label='Maneuvers')

        ax.legend()

        # Keep a reference to the title so we can update it and return it for blitting
        title_obj = ax.set_title("")

        # 2. Init function to give the blitter a clean slate
        def init():
            for i, p in enumerate(Bodys):
                if p.name != elim and lines[i] is not None:
                    lines[i].set_data([], [])
                    full_trails[i].set_data([], [])

            if moon_patch is not None:
                moon_patch.center = (0, 0)

            title_obj.set_text("")

            burn_scatter.set_data([], [])  # Clear the dots

            # Collect all artists to be redrawn
            artists = [title_obj,burn_scatter]
            for line, trail in zip(lines, full_trails):
                if line is not None:
                    artists.extend([line, trail])
            if moon_patch is not None:
                artists.append(moon_patch)

            return artists

        # 3. Animate function (replaces your for loop)
        def animate(k):
            if k > 0:
                for i, p in enumerate(Bodys):
                    if p.name != elim and lines[i] is not None:
                        start = max(0, k - trail_length)

                        # Calculate coordinates
                        x_t = x_all[(i * 2), start:k + 1] - ref_body[0, start:k + 1]
                        y_t = x_all[(i * 2) + 1, start:k + 1] - ref_body[1, start:k + 1]

                        x_f = x_all[(i * 2), 1:k + 1] - ref_body[0, 1:k + 1]
                        y_f = x_all[(i * 2) + 1, 1:k + 1] - ref_body[1, 1:k + 1]

                        # UPDATE existing data
                        lines[i].set_data(x_t, y_t)
                        full_trails[i].set_data(x_f, y_f)

                        # Update the Moon Patch if this is the moon body
                        if len(x_t) > 0:
                            current_x = x_t[-1]
                            current_y = y_t[-1]
                            if i == moon_index and moon_patch is not None:
                                moon_patch.center = (current_x, current_y)

                        # Update the burn locations
                        if len(self.burn_location) > 0:
                            # Convert list of [x, y] to a numpy array for easy slicing
                            burn_x = []
                            burn_y = []
                            for x_burn in self.burn_location:

                                # Extract all X coordinates and all Y coordinates
                                burn_x.append(x_burn[0, 0] - ref_body[0,k])
                                burn_y.append(x_burn[0, 1] - ref_body[1,k])

                            burn_scatter.set_data(np.array(burn_x), np.array(burn_y))
                        else:
                            # If no burns have happened yet, pass empty lists
                            burn_scatter.set_data([], [])
            title_obj.set_text(f"Step {k}")

            # Return the updated artists for this frame
            artists = [title_obj]
            for line, trail in zip(lines, full_trails):
                if line is not None:
                    artists.extend([line, trail])
            if moon_patch is not None:
                artists.append(moon_patch)

            return artists

        # 4. Create the animation
        # interval=10 corresponds to your 0.01s pause.
        num_frames = x_all.shape[1]
        ani = animation.FuncAnimation(
            fig, animate, frames=num_frames, init_func=init,
            interval=10, blit=True
        )

        plt.show()

        # CRITICAL: Always return or assign the animation object.
        # If `ani` gets garbage collected, the animation will freeze entirely.
        return ani








