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
![alt text](https://github.com/BogdanKikriev/Image-Classification-Neural-Network/blob/main/Initial_Run.png?raw=true)


ICNNv1.5 for comparison on the final iteration of the unsupervised portion of the neural network
![alt text](https://github.com/BogdanKikriev/Image-Classification-Neural-Network/blob/main/ICNNv1.5.1.png)

### Current Failed Experiments
- Automatic cluster selection: Forcing the model to prioratize the silhouette score reduces the cluser count from 4 to 2 thus compromising the intended segmentation detailing.
- Majority filtering: Excessive smoothing kernel value yielded poor results due to it removing meaningful geographical structures within the image
- Small-region removal: If you notice there is a small object in the dead center of the image. This object is present in ICNNv1.5 but is missing in the initial run of the model. Small-region removal and smoothing kernel erases meaningful objects due to it's smaller size
- Feature correlation redundancies: Several colors representations in this model end up being judged under the same classification even though Grass =/= Water. 

### Post processing experimentation produced continuously lower silhouette values compared to previous verions
![alt text](https://github.com/BogdanKikriev/Image-Classification-Neural-Network/blob/main/Silhouette_graph.png)

| Experiment Number | Silhouette Value | Davies-Bouldin | Calinski-Harabasz | Visual Quality |
|:----------------:||:----------------:||:-------------:||:----------------:||:-------------:|
||
