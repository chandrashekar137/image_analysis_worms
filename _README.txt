This is a readme for the pipeline that processes the image and calculates coarsegrained quantities.

(I) LOADING THE IMAGE:
- import mrc and load the file: a = mrc.imread('wild46-1um15_R3D.dv')
- Can then convert to a numpy-based array: a = np.array(a)
- First index (if it is a video), is always the frame number
- In case you have a TIFF file, import tifffile and load it by img = tifffile.imread("test-images/bacteria-test.tif") 


(II) PREPROCESSING AND OBTAINING MASK THRESHOLD:

- First subtract image from background (which is gaussian filtered wrt a large area; 6-8x worm length) and smoothen that wrt a smaller length scale. 
- Two length scales in this process: SIGMA_BG and SIGMA_SMOOTH.
- For finding masking thresholds, there can be multiple algorithms (including your own eye-balling methods ;)). I use Li algo. Can verify for every frame easily. 
- b = preprocess(b)
  masked, thr = worm_mask(b)
  Will give you processed image to work with :)

(III) PLOTTING: 

- Mainly two methods written:
- (a) plotting(img, frame_no, xx):: Plotting a simple frame; Has simple colourmap option, histogram option, and plotting a single row/column option. Needs the 2D (or 1D) array, the frame number and the option to do what you want.
- (b) making_multiple_plots(a):: Going through every frame, creating a directory and saving the plot and finally making a video out of it, all in that directory. 
      Can vary three things; i) name of output directory, ii) plot until which frame (default is full; can change if you just want to test something) and iii) Whether you want to make video or not  
      Also invokes plotting_wrt_coherence(), which converts rgb to hsv, that smartly supresses bg noise and plots orientations, nematic fields etc. One important caveat: hsv has range from [0, 1]. So if plotting theta then normalise.

(IV) FOR DENSITY COARSEGRAINING:

- There are two different methods we can compute coarsegrained densities - 
  (a) density_coarsegraining(img, box, threshold):: Simple box-averaging- now every cg box has value between 0 and 1. Caveat: need to be a factor of the total size (i.e. exactly divisible). Threshold comes as external parameter. 
  (b) nematic_fields(theta, mask, W):: Take the masked image and coarsegrain it with gaussian filter. \sigma ~~ 20

(Va) FOR COMPUTING THETA/ORIENTATIONS and COHERENCE:

- For single pixel orientations, compute gradients first (simple numpy's finite difference) Ix and Iy. Then take the outer product of the gradients, coarsegrain it with gaussian filter (\sigma ~ worm width??). 
- Compute theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2 
- Can compute eigenvalues of J as well. calculate coherence from (lam1 - lam2)/(lam1 + lam2)
- Interesting aspect: We can compute theta and coherence only at masked regions as well, theta_masked and coherence_masked, although the latter doesn't quite make sense. 

(Vb) FOR COARSEGRAINED ORIENTATIONS:

- generate theta into Qx = cos(2theta) and Qy = sin(2theta), convoluted with mask. And coarsegrain it with \sigma ~ 20 (W_COARSE)
- This W_COARSE is the same factor by which density is also coarsegrained from mask matrix. 
- director = 0.5 * np.arctan2(Qxy_n, Qxx_n)
- S = np.sqrt(Qxx_n ** 2 + Qxy_n ** 2)

(VI) TO ADD/TEST:

- what happens with orientationpy?
- computation of structure factor