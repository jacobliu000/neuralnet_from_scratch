import random

def create_copy(circle_x, circle_y, circle_r, num):
    inputs = []
    targets = []
    
    half_target = num // 2
    inside_count = 0
    outside_count = 0
    
    # 1. Keep hunting for coordinates until we have a perfect 50/50 split
    while inside_count < half_target or outside_count < half_target:
        # Generate random coordinates between -1 and 1
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        
        # Calculate distance squared from circle center: (x - cx)^2 + (y - cy)^2
        distance_sq = (x - circle_x)**2 + (y - circle_y)**2
        
        # Check if inside the circle radius squared
        if distance_sq <= circle_r**2:
            if inside_count < half_target:
                inputs.append([round(x, 4), round(y, 4)])
                targets.append(1)
                inside_count += 1
        else:
            if outside_count < half_target:
                inputs.append([round(x, 4), round(y, 4)])
                targets.append(0)
                outside_count += 1
                
    # 2. Shuffle them together so the network gets mixed training samples
    combined = list(zip(inputs, targets))
    random.shuffle(combined)
    inputs, targets = zip(*combined)
    
    # 3. Print beautifully formatted Python code to copy-paste
    print("[")
    for inp in inputs:
        print(f"    {list(inp)},")
    print("]")
    
    print("\n[")
    for tar in targets:
        print(f"    {tar},")
    print("]")

# Example run: Creates 100 points for a circle at (0,0) with a 0.6 radius
create_copy(0.5, 0.3, 0.5, 25)