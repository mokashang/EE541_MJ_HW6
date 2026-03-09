"""
Generate Problem 1 PDF: Backpropagation by Hand
EE 541 HW6 - Mengjia Shang
"""
import numpy as np
from fpdf import FPDF

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()

def title(text):
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

def subtitle(text):
    pdf.set_font('Helvetica', 'B', 10)
    pdf.cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

def body(text):
    pdf.set_font('Helvetica', '', 9)
    pdf.multi_cell(0, 5, text)

def mono(text):
    pdf.set_font('Courier', '', 8)
    pdf.multi_cell(0, 4.5, text)

def mono_line(text):
    pdf.set_font('Courier', '', 8)
    pdf.cell(0, 4.5, text, new_x="LMARGIN", new_y="NEXT")

# Network setup
x = np.array([1, -1, 1]).reshape(-1, 1)
W1 = np.array([[1, -2, 1], [3, 4, -2]])
b1 = np.array([[1], [-2]])
W2 = np.array([[1, -2], [3, 4]])
b2 = np.array([[1], [0]])
W3 = np.array([[2, 2], [3, -3], [2, 1]])
b3 = np.array([[0], [-4], [-2]])

# Forward pass
s1 = W1 @ x + b1
a1 = np.maximum(0, s1)
a1d = (s1 > 0).astype(float)
s2 = W2 @ a1 + b2
a2 = np.maximum(0, s2)
a2d = (s2 > 0).astype(float)
s3 = W3 @ a2 + b3
s3s = s3 - np.max(s3)
exp_s3 = np.exp(s3s)
a3 = exp_s3 / np.sum(exp_s3)
y = np.array([[0], [0], [1]])

# Backprop (using approx delta3 ~ [1,0,-1])
delta3 = a3 - y
delta2 = a2d * (W3.T @ delta3)
delta1 = a1d * (W2.T @ delta2)

eta = 0.5
W1n = W1 - eta * (delta1 @ x.T)
b1n = b1 - eta * delta1
W2n = W2 - eta * (delta2 @ a1.T)
b2n = b2 - eta * delta2
W3n = W3 - eta * (delta3 @ a2.T)
b3n = b3 - eta * delta3

def f(v): return f"{v:.4f}" if abs(v-round(v))>1e-8 else str(int(round(v)))

# --- Title ---
pdf.set_font('Helvetica', 'B', 14)
pdf.cell(0, 10, 'EE 541 HW6 - Problem 1: Backprop by Hand', new_x="LMARGIN", new_y="NEXT", align='C')
pdf.set_font('Helvetica', '', 10)
pdf.cell(0, 7, 'Mengjia Shang | 7338151449', new_x="LMARGIN", new_y="NEXT", align='C')
pdf.ln(5)

# --- Part (a) ---
title('Part (a): Feedforward Computation')
body('Input: x = [+1, -1, +1]^T')
pdf.ln(3)

subtitle('Layer 1 (ReLU):')
mono_line('s(1) = W(1)*x + b(1)')
mono_line('     = [[1,-2,1],[3,4,-2]]*[1,-1,1]^T + [1,-2]^T')
mono_line(f'     = [4,-3]^T + [1,-2]^T = [5, -5]^T')
pdf.ln(1)
mono_line(f'a(1) = ReLU(s(1)) = [max(0,5), max(0,-5)]^T = [5, 0]^T')
pdf.ln(1)
mono_line(f'a_dot(1) = ReLU\'(s(1)) = [1, 0]^T')
pdf.ln(3)

subtitle('Layer 2 (ReLU):')
mono_line('s(2) = W(2)*a(1) + b(2)')
mono_line('     = [[1,-2],[3,4]]*[5,0]^T + [1,0]^T')
mono_line(f'     = [5,15]^T + [1,0]^T = [6, 15]^T')
pdf.ln(1)
mono_line(f'a(2) = ReLU(s(2)) = [6, 15]^T')
pdf.ln(1)
mono_line(f'a_dot(2) = ReLU\'(s(2)) = [1, 1]^T')
pdf.ln(3)

subtitle('Layer 3 (Softmax):')
mono_line('s(3) = W(3)*a(2) + b(3)')
mono_line('     = [[2,2],[3,-3],[2,1]]*[6,15]^T + [0,-4,-2]^T')
mono_line('     = [42,-27,27]^T + [0,-4,-2]^T = [42, -31, 25]^T')
pdf.ln(1)
mono_line('a(3) = softmax(s(3))')
mono_line('Subtract max=42 for stability: exp([0,-73,-17])')
mono_line(f'  exp(-17) = {np.exp(-17):.4e}')
mono_line(f'  a(3) ~ [1.0000, ~0, 4.14e-08]^T')
pdf.ln(1)
mono_line('a_dot(3): not needed (softmax output layer)')
pdf.ln(5)

# Summary table for part (a)
subtitle('Feedforward Summary Table:')
pdf.set_font('Courier', '', 8)
pdf.cell(20, 6, 'l:', 1, 0, 'C')
pdf.cell(50, 6, '1', 1, 0, 'C')
pdf.cell(50, 6, '2', 1, 0, 'C')
pdf.cell(60, 6, '3', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.cell(20, 6, 's(l)', 1, 0, 'C')
pdf.cell(50, 6, '[5, -5]^T', 1, 0, 'C')
pdf.cell(50, 6, '[6, 15]^T', 1, 0, 'C')
pdf.cell(60, 6, '[42, -31, 25]^T', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.cell(20, 6, 'a(l)', 1, 0, 'C')
pdf.cell(50, 6, '[5, 0]^T', 1, 0, 'C')
pdf.cell(50, 6, '[6, 15]^T', 1, 0, 'C')
pdf.cell(60, 6, '[~1, ~0, ~4.14e-8]^T', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.cell(20, 6, 'a_dot(l)', 1, 0, 'C')
pdf.cell(50, 6, '[1, 0]^T', 1, 0, 'C')
pdf.cell(50, 6, '[1, 1]^T', 1, 0, 'C')
pdf.cell(60, 6, '(not needed)', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.ln(8)

# --- Part (b) ---
title('Part (b): Backpropagation')
body('Target: y = [0, 0, 1]^T,  Learning rate eta = 0.5')
pdf.ln(3)

subtitle('Output delta (softmax + cross-entropy shortcut):')
mono_line('delta(3) = a(3) - y ~ [1, 0, 0]^T - [0,0,1]^T')
mono_line('        ~ [1, 0, -1]^T')
body('(Since e^42 >> e^25 >> e^(-31), softmax saturates to ~[1,0,0])')
pdf.ln(3)

subtitle('Hidden layer 2 delta:')
mono_line('delta(2) = a_dot(2) .* (W(3)^T * delta(3))')
mono_line('  W(3)^T * delta(3) = [[2,3,2],[2,-3,1]] * [1,0,-1]^T')
mono_line('                    = [2-2, 2-1]^T = [0, 1]^T')
mono_line('  delta(2) = [1,1]^T .* [0,1]^T = [0, 1]^T')
pdf.ln(3)

subtitle('Hidden layer 1 delta:')
mono_line('delta(1) = a_dot(1) .* (W(2)^T * delta(2))')
mono_line('  W(2)^T * delta(2) = [[1,3],[-2,4]] * [0,1]^T = [3, 4]^T')
mono_line('  delta(1) = [1,0]^T .* [3,4]^T = [3, 0]^T')
body('(Second component is 0 because ReLU\'(-5) = 0)')
pdf.ln(3)

# Delta table
subtitle('Delta Summary:')
pdf.set_font('Courier', '', 8)
pdf.cell(20, 6, 'l:', 1, 0, 'C')
pdf.cell(50, 6, '1', 1, 0, 'C')
pdf.cell(50, 6, '2', 1, 0, 'C')
pdf.cell(60, 6, '3', 1, new_x="LMARGIN", new_y="NEXT", align='C')
pdf.cell(20, 6, 'delta(l)', 1, 0, 'C')
pdf.cell(50, 6, '[3, 0]^T', 1, 0, 'C')
pdf.cell(50, 6, '[0, 1]^T', 1, 0, 'C')
pdf.cell(60, 6, '~[1, 0, -1]^T', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.ln(5)

# Weight updates
subtitle('Weight & Bias Updates (W_new = W - eta * delta * a(l-1)^T):')
pdf.ln(2)

subtitle('Layer 1 update:')
mono_line('grad_W(1) = delta(1) * x^T = [3,0]^T * [1,-1,1]')
mono_line('          = [[3,-3,3],[0,0,0]]')
mono_line('W(1)_new = [[1,-2,1],[3,4,-2]] - 0.5*[[3,-3,3],[0,0,0]]')
mono_line('         = [[-0.5, -0.5, -0.5], [3, 4, -2]]')
pdf.ln(1)
mono_line('b(1)_new = [1,-2]^T - 0.5*[3,0]^T = [-0.5, -2]^T')
pdf.ln(3)

subtitle('Layer 2 update:')
mono_line('grad_W(2) = delta(2) * a(1)^T = [0,1]^T * [5,0]')
mono_line('          = [[0,0],[5,0]]')
mono_line('W(2)_new = [[1,-2],[3,4]] - 0.5*[[0,0],[5,0]]')
mono_line('         = [[1, -2], [0.5, 4]]')
pdf.ln(1)
mono_line('b(2)_new = [1,0]^T - 0.5*[0,1]^T = [1, -0.5]^T')
pdf.ln(3)

subtitle('Layer 3 update:')
mono_line('grad_W(3) = delta(3) * a(2)^T = [1,0,-1]^T * [6,15]')
mono_line('          = [[6,15],[0,0],[-6,-15]]')
mono_line('W(3)_new = [[2,2],[3,-3],[2,1]] - 0.5*[[6,15],[0,0],[-6,-15]]')
mono_line('         = [[-1, -5.5], [3, -3], [5, 8.5]]')
pdf.ln(1)
mono_line('b(3)_new = [0,-4,-2]^T - 0.5*[1,0,-1]^T = [-0.5, -4, -1.5]^T')
pdf.ln(5)

# Final answer table
pdf.add_page()
title('Final Answers (Updated Weights & Biases):')
pdf.set_font('Courier', '', 8)

pdf.cell(18, 6, 'l:', 1, 0, 'C')
pdf.cell(58, 6, '1', 1, 0, 'C')
pdf.cell(45, 6, '2', 1, 0, 'C')
pdf.cell(58, 6, '3', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.cell(18, 6, 'delta', 1, 0, 'C')
pdf.cell(58, 6, '[3, 0]^T', 1, 0, 'C')
pdf.cell(45, 6, '[0, 1]^T', 1, 0, 'C')
pdf.cell(58, 6, '~[1, 0, -1]^T', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.cell(18, 12, 'W(l)', 1, 0, 'C')
pdf.cell(58, 12, '[[-0.5,-0.5,-0.5],[3,4,-2]]', 1, 0, 'C')
pdf.cell(45, 12, '[[1,-2],[0.5,4]]', 1, 0, 'C')
pdf.cell(58, 12, '[[-1,-5.5],[3,-3],[5,8.5]]', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.cell(18, 6, 'b(l)', 1, 0, 'C')
pdf.cell(58, 6, '[-0.5, -2]^T', 1, 0, 'C')
pdf.cell(45, 6, '[1, -0.5]^T', 1, 0, 'C')
pdf.cell(58, 6, '[-0.5, -4, -1.5]^T', 1, new_x="LMARGIN", new_y="NEXT", align='C')

pdf.ln(5)
pdf.set_font('Helvetica', 'I', 8)
pdf.multi_cell(0, 4, 'Note: delta(3) uses the exact softmax values. Since s(3)=[42,-31,25], '
    'the softmax is heavily saturated (a1~1, a2~0, a3~4.14e-8). '
    'The approximation delta(3)~[1,0,-1] is accurate to < 10^-7.')

pdf.output('/Users/moka/Documents/EE541/HW6/q1/q1.pdf')
print("q1.pdf generated successfully")
