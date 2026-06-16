import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)


# Load data

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)


# Model

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.fc1 = nn.Linear(64*6*6, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 64*6*6)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

net = Net()


# Train

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

print("Training started...")

for epoch in range(2):
    for inputs, labels in trainloader:
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

print("Training complete!")


# FGSM Attack

def fgsm_attack(image, epsilon, data_grad):
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    return torch.clamp(perturbed_image, -1, 1)


#test fsgm

accuracies = []

def test_fgsm(model, testloader, epsilon):
    correct = 0
    model.eval()

    for data, target in testloader:
        data.requires_grad = True

        output = model(data)
        loss = F.cross_entropy(output, target)

        model.zero_grad()
        loss.backward()

        data_grad = data.grad.data
        perturbed_data = fgsm_attack(data, epsilon, data_grad)

        output = model(perturbed_data)
        pred = output.argmax(dim=1)

        correct += pred.eq(target).sum().item()

    accuracy = correct / len(testset)
    print(f"Epsilon: {epsilon:.3f} \tAccuracy: {accuracy:.4f}")

    accuracies.append(accuracy)  # only addition

#attack
epsilons = [0, 0.01, 0.02, 0.05, 0.1]

for eps in epsilons:
    test_fgsm(net, testloader, eps)

#visualize

plt.figure()
plt.plot(epsilons, accuracies, marker='o')
plt.title("Epsilon vs Accuracy")
plt.xlabel("Epsilon")
plt.ylabel("Accuracy")
plt.grid()

plt.savefig("outputs/epsilon_vs_accuracy.png")
plt.show()


def unnormalize(img):
    return img * 0.5 + 0.5

def visualize_attack(model, testloader, epsilon):
    model.eval()
    dataiter = iter(testloader)
    images, labels = next(dataiter)

    images.requires_grad = True

    output = model(images)
    loss = F.cross_entropy(output, labels)

    model.zero_grad()
    loss.backward()

    data_grad = images.grad.data
    perturbed_images = fgsm_attack(images, epsilon, data_grad)

    output_adv = model(perturbed_images)

    _, pred_orig = torch.max(output, 1)
    _, pred_adv = torch.max(output_adv, 1)

    classes = trainset.classes

    for i in range(5):
        plt.figure(figsize=(6,3))

        # Original
        plt.subplot(1,2,1)
        img = unnormalize(images[i]).detach().cpu().numpy().transpose(1,2,0)
        plt.imshow(img)
        plt.title(f"True: {classes[labels[i]]}\nPred: {classes[pred_orig[i]]}")
        plt.axis('off')

        # Attacked
        plt.subplot(1,2,2)
        img_adv = unnormalize(perturbed_images[i]).detach().cpu().numpy().transpose(1,2,0)
        plt.imshow(img_adv)
        plt.title(f"Adv Pred: {classes[pred_adv[i]]}")
        plt.axis('off')

        plt.savefig(f"outputs/attack_eps_{epsilon}_{i}.png")
        plt.close()

for eps in [0.01, 0.02]:
    visualize_attack(net, testloader, epsilon=eps)
