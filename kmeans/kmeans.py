from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
iris=load_iris()
x=iris.data
xscal=StandardScaler().fit_transform(x)
wcss=[]
for k in range(1,11):
    km=KMeans(n_clusters=k,init='k-means++',random_state=42,n_init=10)
    km.fit(xscal)
    wcss.append(km.inertia_)
plt.plot(range(1,11),wcss,marker='o')
plt.show()
k=3
kmeans=KMeans(n_clusters=k,init='k-means++',random_state=42,n_init=10)
labels=kmeans.fit_predict(xscal)
print(kmeans.cluster_centers_)
print(silhouette_score(xscal,labels))
plt.scatter(xscal[:,0],xscal[:,1],c=labels,cmap='rainbow')
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=200,marker='x')
plt.show()