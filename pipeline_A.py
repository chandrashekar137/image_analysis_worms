import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import matplotlib.colors as mcolors
from scipy import ndimage as ndi
from skimage.filters import threshold_li
from skimage.feature import peak_local_max
import mrc
import imageio.v2 as imageio

# --------------------------------------------------------------------------
# Tunable parameters
# --------------------------------------------------------------------------
#-------- Used in preprocessing
SIGMA_BG       = 40.0   # background-subtraction Gaussian (>> worm width)
SIGMA_SMOOTH   = 1.0    # pre-smoothing before gradients (< worm width)
#-------- Used in structure_tensor_orientation
SIGMA_TENSOR   = 0.3 #5 # structure-tensor integration scale (~ worm width)
#-------- Used in neamatic fields for cg-ing theta values 
W_COARSE       = 20.0    # coarse-graining scale for Q-tensor & density
MASK_FLOOR     = 0.02   # minimum local worm coverage for valid Q
#-------- Used in calculating topological defects
DEFECT_MIN_DIST = 15    # min separation between detected defects (pixels)
DEFECT_THRESH   = 0.002 # magnitude threshold on defect-density field


def preprocess(arr):
    """Background subtract (large Gaussian) and mild denoise."""
    arr = arr.astype(np.float32)
    bg = ndi.gaussian_filter(arr, sigma=SIGMA_BG)
    img = np.maximum(arr - bg, 0)
    img = ndi.gaussian_filter(img, sigma=SIGMA_SMOOTH)
    return img


def structure_tensor_orientation(img, mask):
    """Return (theta, coherence) from the 2D structure tensor.

    theta in [0, pi) is the local long-axis (ridge) orientation.
    coherence in [0, 1] measures local anisotropy.
    """
    Iy, Ix = np.gradient(img)
    Jxx = ndi.gaussian_filter(Ix * Ix, SIGMA_TENSOR)
    Jyy = ndi.gaussian_filter(Iy * Iy, SIGMA_TENSOR)
    Jxy = ndi.gaussian_filter(Ix * Iy, SIGMA_TENSOR)

    trace = Jxx + Jyy
    disc = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy ** 2, 0))
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)

    # Gradient-dominant angle -> rotate 90 deg to get ridge long-axis
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    theta = np.mod(theta, np.pi)

    denom = lam1 + lam2
    threshold = 1e-10 ## 1e-10
    coherence = np.where(denom > threshold, (lam1 - lam2) / np.maximum(denom, threshold), 0.0)
    coherence_masked = np.where(mask, coherence, np.nan)
    theta_masked = np.where(mask, theta, np.nan)
    return theta, theta_masked, coherence, coherence_masked


def worm_mask(img):
    """Binary mask of worms via Li threshold + mild opening."""
    thr = threshold_li(img[img>0])
    m = img > thr
    m = ndi.binary_opening(m, iterations=1)
    return m, thr


def nematic_fields(theta, mask, W):
    """Coarse-grained Q-tensor, scalar order S, director, density.

    Q is computed only where mask is True, then Gaussian-smoothed with
    scale W and normalized by local mask coverage so S is a true director
    order parameter (not just density-weighted).
    """
    Qxx_local = np.cos(2 * theta) * mask
    Qxy_local = np.sin(2 * theta) * mask

    Qxx = ndi.gaussian_filter(Qxx_local, W)
    Qxy = ndi.gaussian_filter(Qxy_local, W)
    cover = ndi.gaussian_filter(mask.astype(np.float32), W)

    valid = cover > MASK_FLOOR
    Qxx_n = np.where(valid, Qxx / np.maximum(cover, 1e-6), 0.0)
    Qxy_n = np.where(valid, Qxy / np.maximum(cover, 1e-6), 0.0)

    S = np.sqrt(Qxx_n ** 2 + Qxy_n ** 2)
    director = 0.5 * np.arctan2(Qxy_n, Qxx_n)
    density = cover
    return Qxx_n, Qxy_n, S, director, density, valid


def topological_defects(Qxx, Qxy, valid_region):
    """Locate +/- 1/2 defects from the Q-tensor winding density.

    Defect density:
        rho_d = (1/2pi) * (d_x Qxx * d_y Qxy - d_y Qxx * d_x Qxy) / |Q|^2
    Integrates to +/- 1/2 around each defect; sign = topological charge.
    """
    dQxx_y, dQxx_x = np.gradient(Qxx)
    dQxy_y, dQxy_x = np.gradient(Qxy)
    modQ2 = Qxx ** 2 + Qxy ** 2 + 1e-8
    dd = (dQxx_x * dQxy_y - dQxx_y * dQxy_x) / (2 * np.pi * modQ2)
    dd = ndi.gaussian_filter(dd, 3) * valid_region

    pos = peak_local_max(dd,  min_distance=DEFECT_MIN_DIST, threshold_abs=DEFECT_THRESH)
    neg = peak_local_max(-dd, min_distance=DEFECT_MIN_DIST, threshold_abs=DEFECT_THRESH)
    return pos, neg, dd



def density_coarsegraining(img, box, threshold):
    ss = np.shape(img) ### 896 = 128*7
    print(ss)
    q = int(int(ss[0])/box)
    dens = np.zeros((q, q))  ### q^2 boxes of box*box dimensions
    for i in range(q):
        for j in range(q):
            arr = img[i*box:(i+1)*box, j*box:(j+1)*box]
            dens[i, j] = np.sum(arr > threshold)/(box*box)
    return(dens)



def structure_factor_2d(rho, pixel_size=1.0):
    Ny, Nx = rho.shape    
    drho = rho - rho.mean()
    
    F = np.fft.fft2(drho)
    N = rho.sum() if rho.sum() > 0 else rho.size
    S = np.abs(F)**2/N
    
    # Center q=0 for plotting
    S = np.fft.fftshift(S)
    
    # Build q-grids in physical units
    qx = 2*np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=pixel_size))
    qy = 2*np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=pixel_size))
    
    return S, qx, qy


def radial_average(S_2d, qx, qy, nbins=100):
    """Azimuthally average S(qx,qy) to get S(q)."""
    QX, QY = np.meshgrid(qx, qy)
    Q = np.sqrt(QX**2 + QY**2)
    
    q_max = Q.max()
    bins = np.linspace(0, q_max, nbins+1)
    q_centers = 0.5*(bins[:-1] + bins[1:])
    
    S_q = np.zeros(nbins)
    for i in range(nbins):
        mask = (Q >= bins[i]) & (Q < bins[i+1])
        if mask.any():
            S_q[i] = S_2d[mask].mean()    
    return q_centers, S_q





def plotting(img, frame_no, xx):
    if xx==1:
        plt.imshow(img, cmap="gray")
        plt.colorbar()  # shows actual pixel value scale
        plt.title(str("Frame = ") + str(frame_no))
        plt.show()

        # If multichannel: pick one channel
        #plt.imshow(img[:, :], cmap="gray")  # first channel

    elif xx==2:
        plt.hist(img.flatten(), bins=100)
        plt.xlabel("Intensity")
        plt.ylabel("Frequency")
        plt.title("Pixel intensity histogram")
        plt.show()

    elif xx==0:  ## single strip plotting
        index = np.linspace(0, len(img), len(img))
        plt.plot(index, img)
        plt.show()

    
def plotting_wrt_coherence(b, theta, coherence):
    hsv = np.zeros((*theta.shape, 3))
    hsv[..., 0] = theta         # hue in [0, 1]
    hsv[..., 1] = 1.0                     # full saturation
    hsv[..., 2] = b / b.max() #coherence              # bright where confident, dark where noise

    rgb = mcolors.hsv_to_rgb(hsv)
    #plt.imshow(rgb, origin='lower')
    #plt.colorbar()
    #plt.show()
    return rgb


def making_multiple_plots(a, video = True):
   
    output_dir = "Structure_Factor"
    s = np.shape(a)
    plot_until = s[0] 

    os.makedirs(output_dir, exist_ok=True)
    for i in range(plot_until): 
        b = a[i][:, :]
        b = preprocess(b)
        masked, thr = worm_mask(b)
        angle, angle_masked, coh, coh_masked = structure_tensor_orientation(b, masked)
        Qxx_n, Qxy_n, S, director, density, valid = nematic_fields(angle, masked, W_COARSE)

        director = (director + np.pi/2)/(np.pi)
        #print(i, director.min(), director.max())        
        #im = density_coarsegraining(b, 4, thr)
        rgb = plotting_wrt_coherence(b, director, coh)


        # S, qx, qy = structure_factor_2d(masked)
        # q_centers, S_q = radial_average(S, qx, qy, nbins=100)


        

        fig, ax = plt.subplots()

        # plt.plot(q_centers, S_q)
        # ax=plt.gca()
        # ax.set_xscale('log')
        # ax.set_yscale('log')


        plt.imshow(rgb, cmap='viridis') #, origin='lower'
        plt.colorbar()
        plt.title(f"Frame {i}")
        fig.savefig(os.path.join(output_dir, f"frame_{i}.png"))
        plt.close(fig)  

       
    if video == True:
        filenames = sorted(
            [f for f in os.listdir(output_dir) if f.endswith(".png")],
            key=lambda x: int(x.replace("frame_", "").replace(".png", ""))
        )

        vid_name = str(output_dir) + ".mp4"
        with imageio.get_writer(os.path.join(output_dir, vid_name), format="ffmpeg", fps=10) as writer:
            for f in filenames:
                frame = imageio.imread(os.path.join(output_dir, f))
                writer.append_data(frame)



a = mrc.imread('wild46-1um15_R3D.dv')
a = np.array(a)
#making_multiple_plots(a, True)  ##### define what to plot and the output_directory

fr = 10
b = a[fr][:, :]
b = preprocess(b)
masked, thr = worm_mask(b)
print(thr)
#angle, angle_masked, coh, coh_masked = structure_tensor_orientation(b, masked)
#Qxx_n, Qxy_n, S, director, density, valid = nematic_fields(angle, masked, W_COARSE)

#cg_density = density_coarsegraining(b, 16, thr)
#plotting(coh, fr, 1)
#plotting(b, fr, 2)
#plotting(b[101], 0)
#plotting_wrt_coherence(b, angle, coh)
#plotting(density, fr, 1)
#plotting(valid, fr, 1)
#plotting(S, fr, 1)
#plotting(cg_density, fr, 1)

################################################################################################################################################################



S, qx, qy = structure_factor_2d(masked)
q_centers, S_q = radial_average(S, qx, qy, nbins=100)

plt.plot(q_centers, S_q)
ax=plt.gca()
ax.set_xscale('log')
ax.set_yscale('log')
plt.show()
################################################################################################################################################################
################################################################################################################################################################
################################################################################################################################################################

def make_figure(raw, mask, theta, coherence, S, director, density,
                pos_defects, neg_defects, outpath):
    lo, hi = np.percentile(raw, [1, 99.5])
    disp = np.clip((raw - lo) / (hi - lo), 0, 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    axes[0, 0].imshow(disp, cmap='gray')
    axes[0, 0].set_title('Raw frame (contrast-stretched)')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(mask, cmap='gray')
    axes[0, 1].set_title(f'Worm mask, fill = {mask.mean():.1%}')
    axes[0, 1].axis('off')

    # Per-pixel orientation as HSV
    H = theta / np.pi
    V = np.clip(coherence, 0, 1)
    Sat = mask.astype(np.float32)
    rgb = hsv_to_rgb(np.stack([H, Sat, V], axis=-1))
    axes[0, 2].imshow(rgb)
    axes[0, 2].set_title('Per-pixel orientation\n(hue=angle, brightness=coherence)')
    axes[0, 2].axis('off')

    im = axes[1, 0].imshow(density, cmap='magma', vmin=0, vmax=density.max())
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046, label='local worm area fraction')
    axes[1, 0].set_title(r'Density field $\rho(x,y)$')
    axes[1, 0].axis('off')

    im = axes[1, 1].imshow(S, cmap='viridis', vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046, label='scalar order S')
    step = 40
    Y, X = np.mgrid[step // 2:raw.shape[0]:step, step // 2:raw.shape[1]:step]
    dth = director[Y, X]
    Ss  = S[Y, X]
    u = np.cos(dth) * Ss * step * 0.45
    v = np.sin(dth) * Ss * step * 0.45
    for sign in (+1, -1):
        axes[1, 1].quiver(X, Y, sign * u, sign * v, angles='xy',
                          scale_units='xy', scale=1, headwidth=0,
                          headlength=0, headaxislength=0, color='white',
                          linewidth=0.8, pivot='middle', alpha=0.9)
    axes[1, 1].set_title(r'$S(x,y)$ and director field')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(disp, cmap='gray')
    if len(pos_defects):
        axes[1, 2].scatter(pos_defects[:, 1], pos_defects[:, 0], s=200,
                           marker='o', facecolors='none', edgecolors='red',
                           linewidths=2, label=f'+1/2 ({len(pos_defects)})')
    if len(neg_defects):
        axes[1, 2].scatter(neg_defects[:, 1], neg_defects[:, 0], s=200,
                           marker='^', facecolors='none', edgecolors='cyan',
                           linewidths=2, label=f'-1/2 ({len(neg_defects)})')
    axes[1, 2].set_title('Topological defects on raw image')
    axes[1, 2].legend(loc='upper right')
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(outpath, dpi=110, bbox_inches='tight')
    plt.close(fig)

##^^ plots everything, no need 

# --------------------------------------------------------------------------
def run(input_npy, output_png):
    raw = np.load(input_npy)
    img = preprocess(raw)
    mask, thr = worm_mask(img)
    theta, coherence = structure_tensor_orientation(img)
    Qxx, Qxy, S, director, density, valid = nematic_fields(theta, mask, W_COARSE)
    pos, neg, _ = topological_defects(Qxx, Qxy, density > 0.05)

    print(f"Shape:            {raw.shape}")
    print(f"Li threshold:     {thr:.1f}")
    print(f"Mask fill:        {mask.mean():.1%}")
    print(f"Coherence mean:   {coherence.mean():.3f}")
    print(f"S (in mask) mean: {S[valid].mean():.3f}")
    print(f"Max density:      {density.max():.3f}")
    print(f"+1/2 defects:     {len(pos)}")
    print(f"-1/2 defects:     {len(neg)}")

    make_figure(raw, mask, theta, coherence, S, director, density,
                pos, neg, output_png)
    print(f"Figure written:   {output_png}")

    return {
        "mask": mask, "theta": theta, "coherence": coherence,
        "Qxx": Qxx, "Qxy": Qxy, "S": S, "director": director,
        "density": density, "pos_defects": pos, "neg_defects": neg,
    }
#make_figure(raw, mask, theta, coherence, S, director, density, pos_defects, neg_defects, outpath)
