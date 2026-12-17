# Image-Classification-Neural-Network
A ML model that was created in order to classify satellite images into predetermined classes. Although the name of ICNN(Image classification Neural Network) may be misleading. I strive to name my projects after what I want them to become rather than what they are currently. As the saying goes "Dress for the job you want and not the job you have". My team doesn't find this very amusing most of the time. The Neural Network portion of the title is the long term objective of this project

## Version 1.x.y — Unsupervised Machine Learning
  The first generation i.e. any version 1.x.y is an Unsupervised image segmentation model using K-means and MiniBatchKmeans clustering to identify distinguishable regions within satellite imagery. 
  The model uses manually engineering feature vectors with RGB, normalized RGB, HSV, and circular hue representation and configurable spatial information 
  ### Main project investigation points 
  - Computation efficiency of different clustering algorithms 
  - Feature standardization and dimensionality reduction.
  - Hyperparameter optimization and feature weighting.
  - Categorical image post-processing.
  - Quantitative clustering performance evaluation.

Model serialization and inference on previously unseen imagery.
In the image below you can find the initial test of the network.
![alt text](https://github.com/BogdanKikriev/Image-Classification-Neural-Network/blob/main/images/Initial_Run.png?raw=true)


ICNNv1.5 for comparison on the final iteration of the unsupervised portion of the neural network
![alt text](https://github.com/BogdanKikriev/Image-Classification-Neural-Network/blob/main/images/ICNNv1.5.1.png)

### Current Failed Experiments
- Automatic cluster selection: Forcing the model to prioratize the silhouette score reduces the cluser count from 4 to 2 thus compromising the intended segmentation detailing.
- Majority filtering: Excessive smoothing kernel value yielded poor results due to it removing meaningful geographical structures within the image
- Small-region removal: If you notice there is a small object in the dead center of the image. This object is present in ICNNv1.5 but is missing in the initial run of the model. Small-region removal and smoothing kernel erases meaningful objects due to it's smaller size
- Feature correlation redundancies: Several colors representations in this model end up being judged under the same classification even though Grass =/= Water. 

### Post processing experimentation produced continuously lower silhouette values compared to previous verions
![alt text](https://github.com/BogdanKikriev/Image-Classification-Neural-Network/blob/main/images/Silhouette_graph.png)

| Experiment Number | Silhouette Value | Davies-Bouldin | Calinski-Harabasz | Visual Quality | Settings |
|:-----------------:|:----------------:|:--------------:|:-----------------:|:--------------:|:--------:|
| 0 | 0.2590 | 1.3140 | 1762.1144 | 3/10 | 5x5 Texture Weight = 0|
| 1 | 0.2663 | 1.2931 | 1767.7130 | 3.5/10 | 5x5 Texture Weight = 0.25|
| 2 | 0.2579 | 1.3293 | 1741.4333 | 3.5/10 | 5x5 Texture Weight = 0.5|
| 3 | 0.2573 | 1.3594 | 1742.9619 | 4/10 | 5x5 Texture Weight = 1.0|
| 4 | 0.2105 | 1.6463 | 1645.0337 | 2/10 | 5x5 Texture Weight = 2.0| 
| 5 | 0.2660 | 1.2939 | 1765.5357 | 5/10 | 3x3 Texture Weight = 0.25|
| 6 | 0.2491 | 1.3588 | 1719.6748 | 5/10 | 3x3 Texture Weight = 0.5| 
| 7 | 0.2542 | 1.3622 | 1703.3510 | 5/10 | 3x3 Texture Weight = 1.0|
| 8 | 0.1959 | 1.7707 | 1533.3109 | 8/10 | 3x3 Texture Weight = 2.0|
| 9 | 0.2395 | 1.3605 | 1748.1321 | 6/10 | 7x7 Texture Weight = 0.25|
| 10 | 0.2378 | 1.3694 | 1738.3414 | 6.5/10 | 7x7 Texture Weight = 0.5|
| 11 | 0.2600 | 1.3540 | 1756.6852 | 7/10 | 7x7 Texture Weight = 1.0|
| 12 | 0.2029 | 1.6565 | 1742.6731 | 8/10 | 7x7 Texture Weight = 2.0|
