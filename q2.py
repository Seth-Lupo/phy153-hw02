import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
import logging

logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')
log = logging.getLogger(__name__)

IMAGES = "report/images"

@njit
def random_walk_2d(n):
    dirs = np.array([[-1,0],[1,0],[0,1],[0,-1]])
    path = np.zeros((n+1, 2), dtype=np.int64)
    for i in range(n):
        path[i+1] = path[i] + dirs[np.random.randint(0, 4)]
    return path

@njit
def random_walk_1d(n):
    path = np.zeros(n+1, dtype=np.int64)
    for i in range(n):
        path[i+1] = path[i] + (1 if np.random.random() < 0.5 else -1)
    return path

@njit
def random_walk_3d(n):
    dirs = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]])
    path = np.zeros((n+1, 3), dtype=np.int64)
    for i in range(n):
        path[i+1] = path[i] + dirs[np.random.randint(0, 6)]
    return path

@njit
def final_displacement_2d(n):
    x, y = 0, 0
    for _ in range(n):
        d = np.random.randint(0, 4)
        if d == 0: x -= 1
        elif d == 1: x += 1
        elif d == 2: y += 1
        else: y -= 1
    return np.sqrt(x*x + y*y)

@njit(parallel=True)
def avg_displacement_2d(n, trials):
    total = 0.0
    for _ in prange(trials):
        total += final_displacement_2d(n)
    return total / trials

@njit
def final_displacement_1d(n):
    x = 0
    for _ in range(n):
        x += 1 if np.random.random() < 0.5 else -1
    return abs(x)

@njit(parallel=True)
def avg_displacement_1d(n, trials):
    total = 0.0
    for _ in prange(trials):
        total += final_displacement_1d(n)
    return total / trials

@njit
def final_displacement_3d(n):
    x, y, z = 0, 0, 0
    for _ in range(n):
        d = np.random.randint(0, 6)
        if d == 0: x -= 1
        elif d == 1: x += 1
        elif d == 2: y -= 1
        elif d == 3: y += 1
        elif d == 4: z -= 1
        else: z += 1
    return np.sqrt(x*x + y*y + z*z)

@njit(parallel=True)
def avg_displacement_3d(n, trials):
    total = 0.0
    for _ in prange(trials):
        total += final_displacement_3d(n)
    return total / trials

@njit
def saw_single_2d(n):
    size = 2 * n + 1
    offset = n
    grid = np.zeros((size, size), dtype=np.int8)
    x, y = 0, 0
    grid[offset, offset] = 1
    path_x = np.zeros(n + 1, dtype=np.int64)
    path_y = np.zeros(n + 1, dtype=np.int64)
    path_len = 1
    dirs = np.array([[-1,0],[1,0],[0,1],[0,-1]])
    for _ in range(n):
        order = np.random.permutation(4)
        moved = False
        for idx in order:
            dx, dy = dirs[idx, 0], dirs[idx, 1]
            nx, ny = x + dx, y + dy
            if grid[nx + offset, ny + offset] == 0:
                x, y = nx, ny
                grid[x + offset, y + offset] = 1
                path_x[path_len] = x
                path_y[path_len] = y
                path_len += 1
                moved = True
                break
        if not moved:
            break
    return x, y, path_len - 1, path_x[:path_len], path_y[:path_len]

@njit
def saw_displacement_2d_jit(n):
    x, y, length, _, _ = saw_single_2d(n)
    return np.sqrt(float(x*x + y*y)), length

@njit
def saw_displacement_rejection(n, max_attempts=100000):
    for _ in range(max_attempts):
        x, y, length, _, _ = saw_single_2d(n)
        if length == n:
            return np.sqrt(float(x*x + y*y)), True
    return 0.0, False

@njit(parallel=True)
def avg_saw_displacement_2d(n, trials):
    total_disp = 0.0
    successful = 0
    for _ in prange(trials):
        d, ok = saw_displacement_rejection(n)
        if ok:
            total_disp += d
            successful += 1
    if successful == 0:
        return 0.0, 0.0
    return total_disp / successful, float(successful) / trials

def self_avoiding_walk_2d(n):
    x, y, length, px, py = saw_single_2d(n)
    return np.column_stack((px, py))

def plot_walks():
    log.info("Generating walk visualizations...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, n in zip(axes, [10, 100, 1000]):
        log.debug(f"Plotting {n}-step walk")
        path = random_walk_2d(n)
        t = np.linspace(0, 1, n+1)
        for i in range(n):
            ax.plot(path[i:i+2,0], path[i:i+2,1], color=plt.cm.viridis(t[i]), linewidth=1.5)
        ax.scatter(path[0,0], path[0,1], c='lime', s=100, zorder=5, edgecolor='black', label='Start')
        ax.scatter(path[-1,0], path[-1,1], c='red', s=100, zorder=5, edgecolor='black', label='End')
        ax.set_title(f'N = {n}')
        ax.set_aspect('equal')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{IMAGES}/walks_2d.png', dpi=150)
    plt.close()
    log.info("Saved walks_2d.png")

def plot_displacement_scaling():
    log.info("Computing displacement scaling...")
    Ns = np.array([10, 25, 50, 100, 250, 500, 1000, 2500, 5000])
    trials = 10000

    log.debug("Warming up JIT...")
    avg_displacement_2d(10, 100)

    displacements = []
    for n in Ns:
        log.debug(f"N={n}, trials={trials}")
        d = avg_displacement_2d(n, trials)
        displacements.append(d)
        log.debug(f"  avg displacement = {d:.4f}")

    displacements = np.array(displacements)

    coeffs = np.polyfit(np.log(Ns), np.log(displacements), 1)
    log.info(f"Fit: displacement ~ N^{coeffs[0]:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(Ns, displacements, 'bo', label='Simulation')
    ax.loglog(Ns, np.exp(coeffs[1]) * Ns**coeffs[0], 'r--', label=f'Fit: $N^{{{coeffs[0]:.2f}}}$')
    ax.loglog(Ns, np.sqrt(Ns), 'g:', label=r'$\sqrt{N}$')
    ax.set_xlabel('N (steps)')
    ax.set_ylabel(r'$\langle |x_N - x_0| \rangle$')
    ax.set_title('Average Displacement vs Walk Length (2D)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{IMAGES}/displacement_scaling.png', dpi=150)
    plt.close()
    log.info("Saved displacement_scaling.png")
    return coeffs[0]

def plot_dimensional_comparison():
    log.info("Computing dimensional comparison...")
    Ns = np.array([10, 25, 50, 100, 250, 500, 1000, 2500])
    trials = 10000

    log.debug("Warming up JIT...")
    avg_displacement_1d(10, 100)
    avg_displacement_3d(10, 100)

    d1, d2, d3 = [], [], []
    for n in Ns:
        log.debug(f"N={n}")
        d1.append(avg_displacement_1d(n, trials))
        d2.append(avg_displacement_2d(n, trials))
        d3.append(avg_displacement_3d(n, trials))

    d1, d2, d3 = np.array(d1), np.array(d2), np.array(d3)

    c1 = np.polyfit(np.log(Ns), np.log(d1), 1)
    c2 = np.polyfit(np.log(Ns), np.log(d2), 1)
    c3 = np.polyfit(np.log(Ns), np.log(d3), 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(Ns, d1, 'ro', label='1D')
    ax.loglog(Ns, d2, 'go', label='2D')
    ax.loglog(Ns, d3, 'bo', label='3D')
    ax.loglog(Ns, np.exp(c1[1]) * Ns**c1[0], 'r--', alpha=0.7)
    ax.loglog(Ns, np.exp(c2[1]) * Ns**c2[0], 'g--', alpha=0.7)
    ax.loglog(Ns, np.exp(c3[1]) * Ns**c3[0], 'b--', alpha=0.7)
    ax.set_xlabel('N (steps)')
    ax.set_ylabel(r'$\langle |x_N - x_0| \rangle$')
    ax.set_title('Displacement Scaling by Dimension')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{IMAGES}/dimensional_comparison.png', dpi=150)
    plt.close()
    log.info("Saved dimensional_comparison.png")

def plot_saw_scaling():
    log.info("Computing self-avoiding walk scaling (rejection sampling)...")
    Ns = np.array([5, 10, 15, 20, 25, 30, 40, 50])
    trials = 2000

    displacements = []
    success_rates = []
    for n in Ns:
        log.debug(f"N={n}, trials={trials}")
        d, sr = avg_saw_displacement_2d(n, trials)
        displacements.append(d)
        success_rates.append(sr)
        log.debug(f"  avg displacement = {d:.4f}, success rate = {sr:.2%}")

    displacements = np.array(displacements)

    coeffs_saw = np.polyfit(np.log(Ns), np.log(displacements), 1)
    log.info(f"SAW Fit: displacement ~ N^{coeffs_saw[0]:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(Ns, displacements, 'bo', label='Self-Avoiding Walk')
    ax.loglog(Ns, np.exp(coeffs_saw[1]) * Ns**coeffs_saw[0], 'r--',
              label=f'Fit: $N^{{{coeffs_saw[0]:.2f}}}$')
    ax.loglog(Ns, 0.88 * np.sqrt(Ns), 'g:', label=r'$0.88\sqrt{N}$ (regular 2D walk)')
    ax.set_xlabel('N (steps)')
    ax.set_ylabel(r'$\langle |x_N - x_0| \rangle$')
    ax.set_title('Self-Avoiding Walk: Displacement vs Length (2D, rejection sampling)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{IMAGES}/saw_scaling.png', dpi=150)
    plt.close()
    log.info("Saved saw_scaling.png")
    return coeffs_saw[0]

def plot_saw_example():
    log.info("Generating SAW visualization...")
    N = 200
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    path_reg = random_walk_2d(N)
    t_reg = np.linspace(0, 1, N+1)
    for i in range(N):
        axes[0].plot(path_reg[i:i+2,0], path_reg[i:i+2,1], color=plt.cm.viridis(t_reg[i]), linewidth=1.5)
    axes[0].scatter(path_reg[0,0], path_reg[0,1], c='lime', s=100, zorder=5, edgecolor='black')
    axes[0].scatter(path_reg[-1,0], path_reg[-1,1], c='red', s=100, zorder=5, edgecolor='black')
    axes[0].set_title(f'Regular Random Walk (N={N})')
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)

    log.debug(f"Finding complete {N}-step SAW (rejection sampling)...")
    attempts = 0
    while True:
        attempts += 1
        path_saw = self_avoiding_walk_2d(N)
        if len(path_saw) - 1 == N:
            break
    log.debug(f"Found after {attempts} attempts")

    t_saw = np.linspace(0, 1, N+1)
    for i in range(N):
        axes[1].plot(path_saw[i:i+2,0], path_saw[i:i+2,1], color=plt.cm.viridis(t_saw[i]), linewidth=1.5)
    axes[1].scatter(path_saw[0,0], path_saw[0,1], c='lime', s=100, zorder=5, edgecolor='black')
    axes[1].scatter(path_saw[-1,0], path_saw[-1,1], c='red', s=100, zorder=5, edgecolor='black')
    axes[1].set_title(f'Self-Avoiding Walk (N={N})')
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{IMAGES}/saw_comparison.png', dpi=150)
    plt.close()
    log.info("Saved saw_comparison.png")

if __name__ == "__main__":
    log.info("Starting random walk simulations")
    plot_walks()
    exponent_2d = plot_displacement_scaling()
    plot_dimensional_comparison()
    plot_saw_example()
    exponent_saw = plot_saw_scaling()
    log.info(f"Results: 2D exponent = {exponent_2d:.4f}, SAW exponent = {exponent_saw:.4f}")
    log.info("Done!")
