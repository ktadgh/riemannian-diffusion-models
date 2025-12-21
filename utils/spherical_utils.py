import matplotlib.pyplot as plt
import numpy as np
import aim
import subprocess
import os
from tqdm import tqdm


def plot_samples_on_sphere(samples, epoch, run, log_to_wandb=True, label=""):
    """
    Create spherical plot of generated samples and log to WandB.

    Args:
        samples: Tensor of generated samples
        epoch: Current epoch number
        log_to_wandb: Whether to log plots to WandB (default: True)
    """

    # Extract position coordinates from samples
    if len(samples.shape) == 2 and samples.shape[1] >= 3:
        xs = samples[:, 0].cpu().detach()
        ys = samples[:, 1].cpu().detach()
        zs = samples[:, 2].cpu().detach()
    elif len(samples.shape) == 3:
        # If samples is 3D, take the final time step
        xs = samples[:, -1, 0].cpu().detach()
        ys = samples[:, -1, 1].cpu().detach()
        zs = samples[:, -1, 2].cpu().detach()
    else:
        # Fallback - flatten and take first 3 coordinates
        samples_flat = samples.view(-1, samples.shape[-1])
        xs = samples_flat[:, 0].cpu().detach()
        ys = samples_flat[:, 1].cpu().detach()
        zs = samples_flat[:, 2].cpu().detach()

    # Create 3D spherical plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Set title
    plt.suptitle(f"Samples {label} - Epoch {epoch}", fontsize=16, y=0.95)

    # Set axis limits
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(-1.5, 1.5)

    # Label the axes
    ax.set_xlabel("X", labelpad=10)
    ax.set_ylabel("Y", labelpad=10)
    ax.set_zlabel("Z", labelpad=10)

    # Plot the generated samples
    ax.scatter(xs, ys, zs, alpha=0.6, s=20, color="blue", label="Generated Samples")

    # Add a translucent grey wireframe of the unit sphere for reference
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 30)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_wireframe(
        x_sphere,
        y_sphere,
        z_sphere,
        color="grey",
        alpha=0.2,
        linestyle="--",
        linewidth=0.5,
    )

    # Set ticks
    ax.xaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
    ax.yaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
    ax.zaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))

    # Adjust tick label size
    ax.tick_params(axis="both", which="major", labelsize=10)

    # Add legend
    ax.legend()
    plt.tight_layout()

    # Log to WandB
    if log_to_wandb:
        run.track(aim.Image(fig), name="generated_samples_sphere")

    plt.close(fig)

    # Create 2D projection plots for better visibility
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    # XY projection
    ax1.scatter(xs, ys, alpha=0.6, s=10, color="blue")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_title("XY Projection")
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect("equal")

    # XZ projection
    ax2.scatter(xs, zs, alpha=0.6, s=10, color="blue")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Z")
    ax2.set_title("XZ Projection")
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect("equal")

    # YZ projection
    ax3.scatter(ys, zs, alpha=0.6, s=10, color="blue")
    ax3.set_xlabel("Y")
    ax3.set_ylabel("Z")
    ax3.set_title("YZ Projection")
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect("equal")

    plt.suptitle(f"Generated Samples Projections - Epoch {epoch}", fontsize=14)
    plt.tight_layout()

    # Log projections to WandB
    if log_to_wandb:
        run.track(aim.Image(fig), name="generated_samples_projections")

    plt.close(fig)


def graph_points_for_video(q, t, alpha=0.1, save_path=None):
    """
    Modified version of your graph_points function that saves frames for video
    """
    xs = q[:, 0]
    ys = q[:, 1]
    zs = q[:, 2]

    # Create a new figure with a larger size
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Set title
    plt.suptitle(f"$t = {t:.3f}$", fontsize=20, y=0.95)

    # Set axis limits to give more space around the plot
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    # Label the axes with padding to avoid overlap
    ax.set_xlabel("X", labelpad=15)
    ax.set_ylabel("Y", labelpad=15)
    ax.set_zlabel("Z", labelpad=15)

    # Plot the data with adjusted alpha and size
    ax.scatter(xs.cpu(), ys.cpu(), zs.cpu(), alpha=alpha, s=1, color="red")

    # Add a translucent grey wireframe of the unit sphere
    u = np.linspace(0, 2 * np.pi, 50)  # Reduced resolution for faster rendering
    v = np.linspace(0, np.pi, 50)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_wireframe(x, y, z, color="grey", alpha=0.25, linestyle="--", linewidth=0.5)

    # Set ticks
    ax.xaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
    ax.yaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
    ax.zaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))

    # Adjust tick label size
    ax.tick_params(axis="both", which="major", labelsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")

    plt.close(fig)


def create_video_from_sim_qps(
    sim_qps,
    random_t=None,
    output_dir="video_frames",
    video_name="sim_qps_evolution.mp4",
    fps=10,
    max_frames=None,
    alpha=0.1,
):
    """
    Create a video from sim_qps data

    Args:
        sim_qps: tensor of shape [batch_size, time_steps, 3] - your simulation data
        random_t: tensor of time values (optional, will create linear spacing if None)
        output_dir: directory to save frames
        video_name: output video filename
        fps: frames per second for output video
        max_frames: maximum number of frames to create (None for all)
        alpha: transparency for scatter points
    """

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get dimensions
    batch_size, time_steps, dims = sim_qps.shape

    # Create time values if not provided
    if random_t is None:
        t_values = np.linspace(0, 1, time_steps)
    else:
        t_values = (
            random_t.squeeze().cpu().numpy() if hasattr(random_t, "cpu") else random_t
        )

    # Determine how many frames to create
    if max_frames is None:
        frame_indices = range(time_steps)
    else:
        # Sample evenly spaced frames
        frame_indices = np.linspace(
            0, time_steps - 1, min(max_frames, time_steps), dtype=int
        )

    print(f"Creating {len(frame_indices)} frames...")

    # Generate frames
    for i, time_idx in enumerate(tqdm(frame_indices)):
        # Use subset of points for better performance (first 1000 points)
        q_at_t = sim_qps[: min(1000, batch_size), time_idx, :]
        t_val = t_values[time_idx] if len(t_values) > time_idx else time_idx

        frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
        graph_points_for_video(q_at_t, t_val, alpha=alpha, save_path=frame_path)

    print(f"Frames saved to {output_dir}/")

    # Create video using ffmpeg
    try:
        cmd = [
            "ffmpeg",
            "-y",  # -y to overwrite output file
            "-framerate",
            str(fps),
            "-i",
            os.path.join(output_dir, "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",  # High quality
            video_name,
        ]

        print(f"Creating video with command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"Video saved as {video_name}")

        # Optionally clean up frames
        cleanup = input("Delete frame files? (y/n): ").lower().strip()
        if cleanup == "y":
            import shutil

            shutil.rmtree(output_dir)
            print(f"Cleaned up {output_dir}/")

    except subprocess.CalledProcessError as e:
        print(f"Error creating video: {e}")
        print("Make sure ffmpeg is installed: pip install ffmpeg-python")
        print("Or install system ffmpeg")
    except FileNotFoundError:
        print("ffmpeg not found. Please install ffmpeg:")
        print("- On Ubuntu/Debian: sudo apt install ffmpeg")
        print("- On macOS: brew install ffmpeg")
        print("- On Windows: download from https://ffmpeg.org/")


# Alternative function using matplotlib animation (no ffmpeg required)
def create_video_matplotlib_animation(
    sim_qps,
    random_t=None,
    video_name="sim_qps_animation.mp4",
    fps=10,
    max_frames=100,
    alpha=0.1,
):
    """
    Create video using matplotlib animation (slower but no external dependencies)
    """
    from matplotlib.animation import FFMpegWriter

    # Get dimensions
    batch_size, time_steps, dims = sim_qps.shape
    
    # Create time values if not provided
    if random_t is None:
        t_values = np.linspace(0, 1, time_steps)
    else:
        t_values = (
            random_t.squeeze().cpu().numpy()
            if hasattr(random_t, "cpu")
            else random_t
        )

    # Sample frames
    frame_indices = np.linspace(
        0, time_steps - 1, min(max_frames, time_steps), dtype=int
    )

    # Set up the figure
    fig = plt.figure(figsize=(10, 8))

    def animate_frame(frame_num):
        fig.clear()
        time_idx = frame_indices[frame_num]
        q_at_t = sim_qps[: min(1000, batch_size), time_idx, :]
        t_val = t_values[time_idx]

        ax = fig.add_subplot(111, projection="3d")

        xs, ys, zs = q_at_t[:, 0], q_at_t[:, 1], q_at_t[:, 2]

        plt.suptitle(f"$t = {t_val:.3f}$", fontsize=20, y=0.95)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)

        ax.set_xlabel("X", labelpad=15)
        ax.set_ylabel("Y", labelpad=15)
        ax.set_zlabel("Z", labelpad=15)

        ax.scatter(xs.cpu(), ys.cpu(), zs.cpu(), alpha=alpha, s=1, color="red")

        # Add wireframe sphere
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_wireframe(
            x, y, z, color="grey", alpha=0.25, linestyle="--", linewidth=0.5
        )

        ax.xaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
        ax.yaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
        ax.zaxis.set_ticks(np.arange(-1.0, 1.1, 0.5))
        ax.tick_params(axis="both", which="major", labelsize=12)

        plt.tight_layout()

    # Create animation
    writer = FFMpegWriter(fps=fps, bitrate=1800)

    print(f"Creating animation with {len(frame_indices)} frames...")
    with writer.saving(fig, video_name, dpi=100):
        for frame_num in tqdm(range(len(frame_indices))):
            animate_frame(frame_num)
            writer.grab_frame()

    plt.close(fig)
    print(f"Animation saved as {video_name}")


def graph_velocities(velocities, run, title="Velocities"):
    """Plot velocity norms over time and track it in WandB."""
    fig, ax = plt.subplots(figsize=(10, 6))
    v = [v.cpu().detach() for v in velocities]
    ax.plot(v, marker="o", linestyle="-", alpha=0.7)

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Velocity Norm")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Track in WandB
    run.track(aim.Image(fig), name=title)

    plt.close(fig)
    return fig


def graph_eigs(angles, eigs, run, title="Eigenvalues"):
    """Plot eigenvalues vs spherical coords."""
    angles = angles.reshape(-1, angles.shape[-1])
    eigs = eigs.reshape(-1, eigs.shape[-1])
    thetas = [v.cpu().detach() for v in angles[:, 0]]
    phis = [v.cpu().detach() for v in angles[:, 1]]
    eigs1 = [eig.cpu().detach() for eig in eigs[:, 0]]
    eigs2 = [eig.cpu().detach() for eig in eigs[:, 1]]
    eigs3 = [eig.cpu().detach() for eig in eigs[:, 2]]
    eigs4 = [eig.cpu().detach() for eig in eigs[:, 3]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(thetas, eigs1)
    ax.scatter(thetas, eigs2)
    ax.scatter(thetas, eigs3)
    ax.scatter(thetas, eigs4)
    ax.set_xlabel("Theta")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(f"{title} - Theta")
    ax.grid(True, alpha=0.3)

    # Track in WandB
    run.track(aim.Image(fig), name=f"{title}_theta")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(phis, eigs1)
    ax.scatter(phis, eigs2)
    ax.scatter(phis, eigs3)
    ax.scatter(phis, eigs4)
    ax.set_xlabel("Phi")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(f"{title} - Phi")
    ax.grid(True, alpha=0.3)

    # Track in WandB
    run.track(aim.Image(fig), name=f"{title}_phi")
    plt.close(fig)
    return fig


def create_video_and_plot(sim_qps, sim_xps, random_t, run):
    """
    creates a video of the forward noising process and a simple 1d scatter plot
    """
    for i in range(3):
        # Create scatter plot and log to WandB
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(random_t.squeeze().cpu(), sim_xps[:, i].detach().cpu(), alpha=0.1)
        ax.set_xlabel("random_t")
        ax.set_ylabel("sim_xp")
        ax.set_title(f"Scatterplot of {'xyz'[i]} vs random_t")

        run.track(aim.Image(fig), name=f"scatter_plot_{'xyz'[i]}")
        plt.close(fig)

    # NEW: Create video from sim_qps evolution
    print("Creating video from simulation evolution...")
    try:
        create_video_matplotlib_animation(
            sim_qps=sim_qps[:2000],  # Use subset for faster processing
            video_name=f"simulation_evolution.mp4",
            fps=5,  # Adjust for smoother/faster playback
            max_frames=150,  # Limit frames for reasonable file size
            alpha=0.15,  # Lower alpha for better visibility with many points
        )
        print('created video')
    except Exception as e:
        print(f"Video creation failed: {e}")

