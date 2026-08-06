GeoDelta - Change detection using AI.

GeoDelta is an application developed using Claude Code used in identifying changes in an areal image of the same area over the years. It detects the change in the area like Terrain, Vegitation, Structures etc.

The app contains the following:
1) Input 1: Users input of the image (Before)
2) Input 2: Users input of the same image (After)
3) Output folder: Path to the output folder where the user wants to store the change summary.
4) Pixel CHange: Uses Image Differencing to detect the change in the pixel values from both the images.
5) Area Change: Uses machine learning model (ResNet18 + UNet). An open source model that can detect the structural changes from both the images.
6) Vegitation Change: Any change in the terrain or vegitation in the area of the images. (Still under development).

