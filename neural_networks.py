import math
import random

def neuron_forward(inputs, weights, bias):
    
    res = 0

    #assume size of inputs and weights are the same
    if (len(inputs) != len(weights)):
        return -1
    
    #multiply weights and inputs
    for i in range(len(inputs)):
        res += inputs[i] * weights[i]

    res += bias 

    #sigmoid
    return 1/(1 + math.exp(-res))

def layer_forward(inputs, layer_weights, layer_biases):
    res = []

    for i in range(len(layer_weights)):
        res.append(neuron_forward(inputs, layer_weights[i], layer_biases[i]))
    
    return res

def network_forward(inputs, network_weights, network_biases):
    current_data = inputs
    for i in range(len(network_weights)):
        current_data = layer_forward(current_data, network_weights[i], network_biases[i])
    
    return current_data

def network_forward_explicit(inputs, network_weights, network_biases):
    all_activations = [inputs]
    current_data = inputs
    for i in range(len(network_weights)):
        current_data = layer_forward(current_data, network_weights[i], network_biases[i])
        all_activations.append(current_data)
    
    return all_activations

def calculate_cost(predicted_outputs, actual_outputs):
    total_cost_sum = 0
    number_of_outputs = 0
    for i in range(len(predicted_outputs)):
        total_cost_sum += (predicted_outputs[i] - actual_outputs[i]) ** 2
        number_of_outputs += 1

    return total_cost_sum / number_of_outputs


def neuron_backward(inputs, activation, answer):
    weights_gradient = []
    base = 2 * (activation - answer) * activation * (1-activation)
    bias_gradient = base
    for i in range(len(inputs)):
        weights_gradient.append(base * inputs[i])
    
    return weights_gradient, bias_gradient


def update_neuron(learning_rate, w_grad, b_grad, weights, bias):
    for i in range(len(weights)):
        weights[i] -= learning_rate * w_grad[i]
    
    bias -= learning_rate * b_grad

    return weights, bias

def network_backward(all_activations, network_weights, target):
    network_w_grads = []
    network_b_grads = []
    
    # STEP 1: Output Layer 
    a_O = all_activations[-1][0]   
                    
    hidden_activations = all_activations[1] 
    
    blame_O = 2 * (a_O - target) * a_O * (1 - a_O)
    
    output_w_grads = []
    for a_H in hidden_activations:
        output_w_grads.append(blame_O * a_H)
    output_b_grad = blame_O
    
    network_w_grads.insert(0, [output_w_grads])
    network_b_grads.insert(0, [output_b_grad])
    
    # STEP 2: Calculate Hidden Blames
    output_weights = network_weights[1][0] 
    hidden_blames = []
    for i in range(len(network_weights[0])):
        raw_blame = blame_O * output_weights[i]
        final_blame = raw_blame * hidden_activations[i] * (1 - hidden_activations[i])
        hidden_blames.append(final_blame)
        
    raw_inputs = all_activations[0] 
    hidden_w_grads = []             
    hidden_b_grads = []             

    for i in range(len(network_weights[0])):
        hidden_w_grads.append([])
        hidden_b_grads.append(hidden_blames[i])
        for j in range(len(raw_inputs)):
            hidden_w_grads[i].append(hidden_blames[i] * raw_inputs[j])

    
    network_w_grads.insert(0, hidden_w_grads)
    network_b_grads.insert(0, hidden_b_grads)
    
    return network_w_grads, network_b_grads

def update_network(hidden_size, w, b, w_g, b_g, lr):
    for i in range(hidden_size):
        w[0][i], b[0][i] = update_neuron(lr, w_g[0][i], b_g[0][i], w[0][i], b[0][i])

    w[1][0], b[1][0] = update_neuron(lr, w_g[1][0], b[1][0], w[1][0], b[1][0])
    return w, b
# ... Your data, weights initialization, and training loop go below here ...    

train_inputs = [

    [0.0532, 0.111],
    [0.2872, -0.2402],
    [0.5392, -0.7948],
    [0.2547, 0.3787],
    [0.3013, 0.2115],
    [-0.5843, -0.351],
    [-0.4484, 0.5977],
    [0.91, 0.1137],
    [0.6565, 0.3815],
    [0.4788, 0.0632],
    [0.7725, -0.1153],
    [-0.4194, -0.7814],
    [0.3689, 0.4471],
    [0.4921, -0.4868],
    [-0.5328, 0.6968],
    [0.5813, -0.0618],
    [-0.6062, -0.4957],
    [0.3886, 0.6337],
    [0.8809, 0.0345],
    [0.1935, 0.3876],
    [0.91, 0.0139],
    [0.9339, 0.6186],
    [-0.9925, 0.816],
    [-0.0247, 0.7194],
    [-0.1868, 0.6601],
    [0.0252, -0.0311],
    [-0.4585, 0.6684],
    [0.4043, 0.3254],
    [-0.6059, 0.5603],
    [-0.6968, 0.9969],
    [0.7097, 0.2648],
    [0.7794, 0.558],
    [0.7277, 0.4591],
    [0.4752, 0.4278],
    [-0.1902, -0.3364],
    [0.0309, 0.4158],
    [-0.8243, 0.8133],
    [0.2968, -0.0108],
    [0.9002, 0.4139],
    [-0.2139, -0.5658],
    [-0.6934, 0.3667],
    [0.8924, 0.4388],
    [0.5472, -0.4384],
    [0.466, 0.8618],
    [-0.989, -0.6229],
    [-0.1641, -0.1859],
    [0.6411, -0.6676],
    [0.2649, 0.2263],
    [-0.8957, 0.1119],
    [0.4418, 0.6778],
    [0.2897, 0.7375],
    [0.0292, 0.2225],
    [0.3279, -0.0038],
    [-0.8279, 0.8821],
    [-0.7871, 0.9089],
    [-0.2355, -0.9654],
    [0.6648, -0.214],
    [-0.5321, -0.469],
    [-0.8103, -0.3833],
    [-0.8453, -0.436],
    [-0.235, 0.5738],
    [0.1827, 0.2771],
    [0.2846, 0.5636],
    [-0.3138, 0.4678],
    [0.0952, 0.3419],
    [0.1321, -0.7492],
    [0.8257, 0.5598],
    [0.3951, -0.7956],
    [0.1434, 0.4765],
    [0.7526, -0.1195],
    [0.4619, 0.6833],
    [0.8401, -0.6986],
    [0.2294, 0.2274],
    [0.6318, 0.0986],
    [-0.1727, -0.0592],
    [-0.6608, 0.6358],
    [0.1898, 0.0874],
    [0.7441, 0.0279],
    [0.2168, 0.0593],
    [0.5175, 0.6086],
    [0.4091, 0.16],
    [-0.3627, 0.4555],
    [0.6924, 0.6604],
    [0.1671, 0.8327],
    [-0.271, -0.0436],
    [-0.8592, 0.2817],
    [0.6832, -0.1408],
    [0.7929, 0.1258],
    [-0.8266, -0.3335],
    [0.662, 0.0939],
    [0.8287, -0.2894],
    [0.2046, 0.4603],
    [0.2358, 0.4286],
    [-0.8922, -0.9973],
    [0.8287, 0.1319],
    [0.3764, -0.9266],
    [0.1279, 0.2933],
    [-0.0108, 0.025],
    [-0.352, -0.7178],
    [0.691, -0.115],
]
train_targets = [
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    1,
    1,
    1,
    1,
    0,
    1,
    0,
    0,
    1,
    0,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    1,
    1,
    0,
    1,
    0,
    1,
    1,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    1,
    1,
    0,
    1,
    1,
    0,
    0,
    1,
    1,
    1,
    1,
    1,
    0,
    1,
    0,
    0,
    0,
    1,
    1,
    0,
    1,
    0,
    1,
    1,
    0,
    1,
    0,
    1,
    0,
    0,
    1,
]

test_inputs = [
    [0.0988, 0.5753],
    [0.5928, 0.1859],
    [0.5938, 0.3699],
    [0.5384, 0.1683],
    [-0.6552, -0.7252],
    [-0.9946, -0.0858],
    [-0.979, -0.3723],
    [0.6627, 0.4453],
    [-0.9468, 0.5825],
    [0.2139, 0.2062],
    [-0.5895, 0.1829],
    [-0.3206, -0.1679],
    [-0.6786, 0.5373],
    [0.5839, -0.1353],
    [0.441, -0.2174],
    [0.2901, 0.6218],
    [-0.3797, 0.468],
    [-0.5336, -0.8597],
    [0.1329, 0.0499],
    [0.1615, 0.6319],
    [-0.3053, 0.2979],
    [-0.7349, -0.2734],
    [0.6127, 0.0293],
    [0.7202, 0.7262],
]
test_targets = [
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    1,
    0,
    1,
    0,
    0,
    0,
    1,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    1,
    1,
]
weights = [[[random.uniform(-1,1) for _ in range(2)] for _ in range(4)], [[random.uniform(-1,1) for _ in range(4)]]] #2 4 1
biases = [
    [0, 0, 0, 0],
    [0]

]
learning_rate = 0.05

for epoch in range(20001):

    ind = random.randint(0, len(train_inputs)-1)
    inps = train_inputs[ind]
    target = train_targets[ind]
    activations = network_forward_explicit(inps, weights, biases)
    w_grad, b_grad = network_backward(activations, weights, target)

    weights, biases = update_network(len(weights[0]), weights, biases, w_grad, b_grad, learning_rate)

    if epoch % 1000 == 0:
        calc = []
        for i in range(len(test_inputs)):
            calc.append(network_forward(test_inputs[i], weights, biases)[0])
        
        print("epoch", epoch, "cost ", calculate_cost(calc, test_targets))


print(weights)
print(biases)