import cv2
import numpy as np
import matplotlib.pyplot as plt

def display_image(title,image):
    plt.figure(figsize=(8,8))
    if len(image.shape)==2: #Grayscale image
        plt.imshow(image,cmap="gray")
    else: #Colour image
        plt.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

def edge_detection(imagepath):
    image=cv2.imread(imagepath)
    if image is None:
        print("Error image not found")
        return
    #Covert to grayscale
    grayimage=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    
    display_image("orignal grayscale image" , grayimage)
    print("select a option")
    print("1.Sobel Edge detection")
    print("2.Canny Edge detection")
    print("3.Laplacian Edge detection")
    print("4.Gaussian Smoothing")
    print("5. Median filtrering")
    print("6. Exit")
    while True:
        choice=input("Enter a choice between 1 to 6")
        if choice=="1": #Sobel edge detection
            sobelx=cv2.Sobel(grayimage,cv2.CV_64F,1,0,ksize=3)
            sobely=cv2.Sobel(grayimage,cv2.CV_64F,0,1,ksize=3)    
            combinesobel=cv2.bitwise_or(sobelx.astype(np.uint8),(sobely.astype(np.uint8)))
            display_image("Sobel edge detection" , combinesobel)
        if choice=="2":#Canny edge detection
            lower=int(input("Enter lower threshhold"))
            upper=int(input("enter upper threshhold"))
            edges=cv2.Canny(grayimage,lower,upper)
            display_image("Canny edge detection",edges)
        if choice=="3": #Laplacian
            laplacian=cv2.Laplacian(grayimage,cv2.CV_64F)
            display_image("Laplacian edge detection" , np.abs(laplacian).astype(np.uint8))
        if choice=="4": #Gaussian smoothing
            kernel_size=int(input("Enter kurnal size in odd number"))
            blurred=cv2.GaussianBlur(image,(kernel_size,kernel_size),0)
            display_image("gausian blurred image" , blurred)
        if choice=="5": #Median filtrering
            kernel_size=int(input("Enter kernal_size in odd number"))
            median_filter=cv2.medianBlur(image,kernel_size)
            display_image("Median filtered image",median_filter)
        if choice=="6": #Exit
            print("Exiting")
            break
        else:
            print("Invalid choice! enter a number between 1 to 6")

edge_detection("example.jpg")


            


    





