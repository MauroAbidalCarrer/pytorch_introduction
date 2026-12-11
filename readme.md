# pyTorch guide
*⚠️This is a guide that I made to show you how I use pyTorch. This might not be THE best way to use it.*  
This tutorial assumes that you are familiar w/ python, deep learning theorical fundamentals and tensor/ndarray manipulations/operations.  

In this tutorial we will learn the fundamentals of pyTorch by fitting vision datasets of increasing difficulty.  
We will tackle MNIST, CIFAR10 and leaffliction.  

### Installation
The best python package manager is `uv`, no questions asked.  

> Torch wheights aroud ~2GBs.  
> If you are a 42 school student constrained by your session storage you may want to execute the following commands:
> ```
> mkdir -p ~/sgoinfre/venvs/leaffliction
> # Tells uv to install the packages in sgoinfre 
> export UV_PROJECT_ENVIRONMENT=$HOME/sgoinfre/venvs/leaffliction # instead of the repo
> # Tells uv to not print warnings that I ... don't understand
> export UV_LINK_MODE=copy 
> ```

Then to install pyTorch simply do in a new directory:
```
uv init 
uv add torch torch
```

### Fit the MNIST dataset
<div align="center">
  <img src="https://storage.googleapis.com/kaggle-datasets-images/5069952/8496577/2886b3eedced03eb21c75b65f4476a82/dataset-card.png?t=2024-05-23-14-00-24" width="50%">
</div>
The mnist is one of the easiest datasets that we can fit.  
To do so we will implement the bare minimum code to train a small model on it.  
The training loop looks something like that:

<div align="center">
  <img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSNqBUffj-CoJJ7klqaFc-xdZWznxy5vFlhx37baywV_AOkwnWADRjJQvs&s=10" width="50%">
</div>

#### Datasets and DataLoaders
The first we are going to need to fit the dataset is ... the dataset obviously.  
> PyTorch defines two primitives to represent the dataset and access it:
> Code for processing data samples can get messy and hard to maintain; we ideally want our dataset code to be decoupled from our model training code for better readability and modularity.  
> PyTorch provides two data primitives: torch.utils.data.DataLoader and torch.utils.data.Dataset that allow you to use pre-loaded datasets as well as your own data.  
> Dataset stores the samples and their corresponding labels, and DataLoader wraps an iterable around the Dataset to enable easy access to the samples.

Note: You don't HAVE TO use Dataset and DataLoader classes to train a model(Adrew Karpathy didn't use them for its [GPT-2 tutorial](https://youtu.be/l8pRSuU81PU?si=Hgr8ZQHjhKEvL3GG)). Tho for most projects it is better to use them.


Thankfully [torchvision](https://docs.pytorch.org/vision/stable/index.html), a library that provides vision specific features to pyTorch, has already implemented this dataset for us!  
Don't worry we will implement ours later for leafliction.  
Let's also install torchvision: `uv add torchvision`
To get the mnist datasets you simply need instantiate [torchvision.datasets.MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html).  
```python
import torchvision


training_dataset = torchvision.datasets.MNIST(root="./artifacts/datasets/cifar10/", train=True, download=True)
validation_dataset = torchvision.datasets.MNIST(root="./artifacts/datasets/cifar10/", train=False)
```
This will take care of downloading the dataset if it is not already present.  
Let's try to visualize a sample of the dataset.  

All torch datasets must implement these three following dunder methods: `__init__`, `__len__`, and `__getitem__`.   
Meaning that we can get their length and access any of the items independently.  
Let's see what we get if we 
```python
print("Number of samples in training dataset:", len(training_dataset))
print(training_dataset[0])
```
output:
```
Number of samples in training dataset: 60000
(<PIL.Image.Image image mode=L size=28x28 at 0x7F60F4044550>, 5)
```
The returned sample is a tuple of a pil image and its label.  
Here the label is 5 so the image should be a hand written 5.  
This is nice but what we really need is a tensor that we can actually work w/.  
To convert the pil image we can use torch vision's transforms.  
`Transforms` are tensor operations glorified to classes that allow us to preprocess the samples before passing them to our model.  
```python 
from torchvision.transforms import v2
```
Why "v2" you may ask? Because it's the latest version, `torchvisioon.transforms` is the legacy implementation and is here for backward compatibility.  
Now we can convert the PIL image into a Tensor using the `ToTensor` transform:
```python
v2.ToTensor()(training_dataset[0])
```
output:
```
(tensor([[[...]]]), 5)
```
> I'll take care of the deprication warning in another version of the guide. 
Note that the transform properly handled the tuple w/o touching the label and only modifying the image into tensor.  
Let's visualize the shape of the sample. Tensors behave very simillarly to Numpy's ndarrays so we can simply do
```python
transform = v2.ToTensor()
img, label = transform(training_dataset[0])
print(img.shape)
```
output:
```
torch.Size([1, 28, 28])
```
Now let's visualize it w/ plotly express:
```
uv add plotly
```python
import plotly.express as px
px.imshow(img).show()
```
You should see something like this pop up in your browser:
![first_mnist_sample_plt](miscellaneous/first_mnist_sample_plt.png)  

We will also need to "standard normalize"(substract the mean then divide by std) the samples.
To do so we can use the transform `Normalize`.  
We could call them one after the other but eventually we will have a lot of transforms and this method would get out of hand.  
To call them all at once we can wrap them in yet another transform called `Compose`.  
```python
my_transfrom = v2.Compose([
  v2.ToTensor(),
  v2.Normalize((0.1307,), (0.3081,)), # Mean and std of the mnist dataset
])
```
To avoid having to call the transform every time we draw a sample out of the dataset we will pass the transform to the dataset instantiation.  
*Note that dataset don't necessarely accept transforms in their init.*  
```python
training_dataset = torchvision.datasets.MNIST(root="./artifacts/datasets/cifar10/", train=True, download=True, transform=my_transfrom)
validation_dataset = torchvision.datasets.MNIST(root="./artifacts/datasets/cifar10/", train=False, transform=my_transfrom)
```
Great, now we will use the DataLoader to iterate over batches of samples during our training loop.   
The `DataLoader` constructor has a long signature but the only params that we really care about are:  
`DataLoader(dataset: Dataset, batch_size: int, shuffle: bool)`.  
The first two should be pretty explicit.  
The third one determines whether the samples should be iterated on in random order or not.  
This is more important than it may seem as some datasets are sorted by class.    
The TL;DR of DataLoaders: 
-   `len(dataloader)` returns the number of batches.
-   `for batch in dataloader` will allow you to iterate over all the batches of the dataset the dataloader.
-   I would suggest using one data loader for each dataset split. 

Let's create our two dataloaders:
```python
from torch.utils.data import DataLoader

train_dl = DataLoader(training_dataset, batch_size=32, shuffle=True)
val_dl = DataLoader(training_dataset, batch_size=32, shuffle=False)
```
Now let's viz a batche:
```python
val_dl_iter = iter(val_dl)
first_batch_imgs, first_batch_labels = next(val_dl_iter)
px.imshow(second_batch_imgs[:6, 0], facet_row=0, facet_col_wrap=3).show()
```
#### Models
To fit a model to the dataset now that we have a dataset, we need... you guessed it, a model.  
In pyTorch, models are classes that inherit from the `torch.nn.Module` class.  
Modules implement the `__call__` dunder method allowing them to apply their operations on an input by simply calling them `module(input)`.  
Modules can also contain other Modules, allowing them to be nested in a tree structure. You can assign the submodules as regular attributes.  
Let's create a simple MLP for now:
```python
import torch
import torch.nn.functional as F


class MyMLP(torch.nn.Module):
    """A three layers deep multi layer perceptron with parametrable bottleneck dimension size."""
    def __init__(self, hidden_size: int):
        super().__init__()
        # An image is 28 * 28 pixels so we will 
        self.first_layer = torch.nn.Linear(28 ** 2, hidden_size)
        self.second_layer = torch.nn.Linear(hidden_size, hidden_size)
        self.last_layer = torch.nn.Linear(hidden_size, 10)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # We want to flatten each image, not all the batch
        x = torch.flatten(x, start_dim=1) 
        x = self.first_layer(x)
        x = F.relu(x)
        x = self.second_layer(x)
        x = F.relu(x)
        x = self.last_layer(x)
        # DO NOT apply softmax at the end! It will be incorporated in cross entropy loss.
        return x
```

The forward method of a module will be wrapped by some magic into the `__call__` method (I assume that the Module base class takes care of that?).  
This is the method that you want to implement to define how your model handles its input.  
Let's pass it a batch:
```python
my_model = MyMLP(64)
x, y_true = next(iter(val_dl))
y_hat = my_model(x)
print(y_hat)
print("x:", x.shape, x.dtype)
print("y_true:", y_true.shape, y_true.dtype)
print("y_hat:", y_hat.shape, y_hat.dtype)
```
output:
```
tensor([[...]])
x: torch.Size([32, 1, 28, 28]) torch.float32
y_true: torch.Size([32]) torch.int64
y_hat: torch.Size([32, 10]) torch.float32
```
`x` is fairly easy to interpret it has a shape `[batch_size, channel, width, height]` so here we have.  
So we see that we have a batch of 32 samples, one channel (grayscale images), of images of 28 by 28.  
An element of that tensor represents the intensity of a pixel of a sample. 
example: `x[3, 0, 5, 3]` is the intensity of the pixel of the 4th sample at the 6th row and fourth column (remember that indices start at 0). 

`y_true` is a vector of size batch_size, an element of `y_true` represents the class of the corresponding sample.
example: `y_true[3]` is the class of the fourth sample.

`y_hat` has a shape `[batch_size, n_classes(10, one for each digit)]` represents the probabilities of each sample belonging to a class.  
example: `softmax(y_hat[3, 2], dim=1)` is the probability of the fourth sample belonging to the third class.   

#### Loss
To complete the forawrd training pass we need to compute the loss of the model.  
In classification tasks we usually use the cross entropy loss.   
PyTorch conviniently implements this loss w/ the `torch.nn.CrossEntropy` class.  

```python
# For whatever reason it's a convention to call the loss computing object "criterion"
criterion = torch.nn.CrossEntropy()
```
The class is a glorified function, we will leave its constructor parameters to default.  
Now let's compute the loss of a the first batch:
```python
loss = citerion(y_hat, y_true)
print(loss)
```
#### Optimizer
Now that we have a data set, a way to iterate over it and process it