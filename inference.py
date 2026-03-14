import torch
from torchvision import datasets, transforms
from model import CNN
import matplotlib.pyplot as plt

device = torch.device("cpu")

transform = transforms.Compose([transforms.ToTensor()]) # Define a transformation to convert images to tensors

# What's tensor here?

# A tensor is a multi-dimensional array that can hold data of various 
# types (like integers, floats, etc.).

test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)

model = CNN().to(device) # Instantiate the CNN model and move it to the specified device (CPU in this case)

model.load_state_dict(torch.load("MNIST_CNN_Model.pth")) # Load the trained model parameters from the saved file "MNIST_CNN_Model.pth"

model.eval() # Set the model to evaluation mode, which is necessary for inference to disable dropout and batch normalization layers if they were used during training

images, labels = next(iter(test_loader)) # Get a batch of test images and their corresponding labels from the test data loader

images = images.to(device) # Move the images to the same device as the model (CPU in this case) for inference

with torch.no_grad(): # Disable gradient calculation for inference, which reduces memory usage 
                      # and speeds up computations since we don't need gradients for backpropagation during inference

    outputs = model(images)

    _, predicted = torch.max(outputs, 1) # Get the predicted class by finding the index of the maximum output value for each image

img = images.cpu().squeeze() # Move the image back to CPU and remove any singleton dimensions for visualization

plt.imshow(img, cmap="gray")
plt.title(f"Predicted: {predicted.item()} | Actual: {labels.item()}")
plt.show()