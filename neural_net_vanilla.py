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

def fill_weights_biases(layers):
    weights = []
    biases = []
    for i in range(1, len(layers)):
        weights.append([])
        biases.append([])
        for j in range(layers[i]):
            weights[i-1].append([random.random() for _ in range(layers[i-1])])
            biases[i-1].append(0)
        
    return weights, biases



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

