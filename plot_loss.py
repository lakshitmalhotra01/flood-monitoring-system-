import matplotlib.pyplot as plt

loss = [223.7271,158.6313,151.9747,145.0834,137.1773,
        129.9401,126.5503,120.7290,122.6989,119.5293]

epochs = range(1,11)

plt.plot(epochs, loss, marker='o')
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()