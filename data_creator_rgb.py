import random

def create_data(size):
    half_target = size // 2

    light_count = 0
    dark_count = 0

    inputs = []
    outputs = []

    while (light_count < half_target or dark_count < half_target):
        r = random.random()
        g = random.random()
        b = random.random()

        luminance = (0.299 * r + 0.587 * g + 0.114 * b)

        if luminance > 0.5:
            if (light_count < half_target):
                inputs.append([r, g, b])
                outputs.append(1)
                light_count += 1
        else:
            if (dark_count < half_target):
                inputs.append([r, g, b])
                outputs.append(0)
                dark_count += 1

    return inputs, outputs

#I, O = create_data(100)
I, O = create_data(25)

print(I)
print(O)