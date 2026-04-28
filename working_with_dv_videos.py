import mrc
import numpy as np 
import matplotlib.pyplot as plt
import imageio
import glob


a = mrc.imread('wild46-1um15_R3D.dv')
a = np.array(a)
# print(a.shape)
# print(a.dtype)




def plotting(img, xx):
    if xx==1:
        plt.imshow(img, cmap="gray")
        plt.colorbar()  # shows actual pixel value scale
        plt.show()

        # If multichannel: pick one channel
        #plt.imshow(img[:, :], cmap="gray")  # first channel

    elif xx==2:
        plt.hist(img.flatten(), bins=100)
        plt.xlabel("Intensity")
        plt.ylabel("Frequency")
        plt.title("Pixel intensity histogram")
        plt.show()


def masking(img):
    mm=np.min(img)
    ss=np.shape(img)
    counts, bin_edges = np.histogram(img.flatten(), bins=100)
    ## Find the bin with the highest count
    max_bin_index = np.argmax(counts)
    max_bin_value = bin_edges[max_bin_index]

    for i in range(int(ss[0])):
        for j in range(int(ss[1])):
            #img[i, j] = img[i, j] - max_bin_value
            img[i, j] = img[i, j] - mm
            
    
    mx = np.max(img)
    md = np.median(img)

    return(img)



############# density coarsegraining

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

#print(density_coarsegraining(b, 8))


def counting_bright_worms(img, threshold, plotting = False):
    ss = np.shape(img) ### 896 = 128*7
    print(ss)
    
    bright = []
    for i in range(ss[0]):
        for j in range(ss[1]):
            if img[i, j] > threshold:
                bright.append([i, j])
    
    if plotting==True:
        arr = np.zeros(ss)
        for i in bright:
            arr[i[0], i[1]] = 1

        arr =arr[500:650, 500:750]
        
        plt.imshow(arr, cmap="gray")
        plt.colorbar()  # shows actual pixel value scale
        plt.show()

        # # If multichannel: pick one channel
        # plt.imshow(img[:, :], cmap="gray")  # first channel        
    return bright





t = 1
b = a[t]


b = masking(b) 
plotting(b, 1)

#b = density_coarsegraining(b, 1, 2400)
#plotting(b[400:600, 400:600], 1)


# bright = counting_bright_worms(b, 2500, True)
# print(bright)
# print(len(bright))




#plotting(b, 1)












# images = sorted(glob.glob("frames/*.png"))
# frames = [imageio.imread(p) for p in images]
# imageio.mimwrite("output.mp4", frames, fps=24)



























np.save("wild46-1um15_R3D.npy", b)
# np.savetxt("wild46-1um15_R3D.txt", a.reshape(-1, a.shape[-1]), fmt="%d")