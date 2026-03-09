"""
Generate Problem 2 PDF: Backprop Initialization for Multiclass Classification
EE 541 HW6 - Mengjia Shang
"""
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
    pdf.set_x(10)
    pdf.set_font('Helvetica', '', 9)
    pdf.multi_cell(0, 5, text)

def mono(text):
    pdf.set_x(10)
    pdf.set_font('Courier', '', 8)
    pdf.cell(0, 4.5, text, new_x="LMARGIN", new_y="NEXT")

# Title
pdf.set_font('Helvetica', 'B', 14)
pdf.cell(0, 10, 'EE 541 HW6 - Problem 2', new_x="LMARGIN", new_y="NEXT", align='C')
pdf.set_font('Helvetica', '', 10)
pdf.cell(0, 7, 'Backprop Initialization for Multiclass Classification', new_x="LMARGIN", new_y="NEXT", align='C')
pdf.cell(0, 7, 'Mengjia Shang | 7338151449', new_x="LMARGIN", new_y="NEXT", align='C')
pdf.ln(5)

title('Goal: Show delta = a - y when y is one-hot')
pdf.ln(2)

body('We have:')
mono('  delta = grad_s(C) = A_dot * grad_a(C)')
body('where:')
mono('  a = h(s) = softmax(s)')
mono('  C = -sum_i y_i * ln(a_i)   (cross-entropy)')
mono('  A_dot = dh/ds   (Jacobian, numerator convention)')
mono('  y is one-hot: y_t = 1 for true class t, y_j = 0 otherwise')
pdf.ln(5)

subtitle('Step 1: Gradient of cross-entropy w.r.t. activations')
pdf.ln(1)
mono('  C = -sum_i y_i * ln(a_i)')
mono('  dC/da_i = -y_i / a_i')
pdf.ln(1)
body('So:')
mono('  grad_a(C) = [-y_1/a_1, -y_2/a_2, ..., -y_M/a_M]^T')
pdf.ln(4)

subtitle('Step 2: Jacobian of softmax')
pdf.ln(1)
body('The softmax function is:')
mono('  a_i = exp(s_i) / sum_k exp(s_k)')
pdf.ln(1)
body('Taking partial derivatives:')
mono('  da_i/ds_j = a_i*(1 - a_i)   if i = j')
mono('  da_i/ds_j = -a_i*a_j        if i != j')
pdf.ln(1)
body('Compactly:  da_i/ds_j = a_i*(delta_ij - a_j)')
body('where delta_ij is the Kronecker delta.')
pdf.ln(1)
body('In the numerator convention, [A_dot]_{i,j} = da_j/ds_i:')
mono('  [A_dot]_{i,j} = a_j*(delta_ij - a_i)')
pdf.ln(4)

subtitle('Step 3: Compute delta = A_dot * grad_a(C)')
pdf.ln(1)
body('The i-th component:')
mono('  delta_i = sum_j [A_dot]_{i,j} * (dC/da_j)')
mono('         = sum_j a_j*(delta_ij - a_i) * (-y_j/a_j)')
mono('         = sum_j (delta_ij - a_i) * (-y_j)')
pdf.ln(1)
body('Expanding the sum:')
mono('  delta_i = (1 - a_i)*(-y_i) + sum_{j!=i} (-a_i)*(-y_j)')
mono('         = -y_i + a_i*y_i + a_i * sum_{j!=i} y_j')
pdf.ln(1)
body('Since y is one-hot, sum_j y_j = 1, so sum_{j!=i} y_j = 1 - y_i.')
body('Substituting:')
mono('  delta_i = -y_i + a_i*y_i + a_i*(1 - y_i)')
mono('         = -y_i + a_i*y_i + a_i - a_i*y_i')
mono('         = a_i - y_i')
pdf.ln(3)

# Box the answer
pdf.set_draw_color(0, 0, 0)
pdf.set_line_width(0.5)
x0 = 30
y0 = pdf.get_y()
pdf.rect(x0, y0, 140, 12)
pdf.set_font('Courier', 'B', 11)
pdf.cell(0, 12, 'delta = a - y     (QED)', new_x="LMARGIN", new_y="NEXT", align='C')
pdf.set_line_width(0.2)
pdf.ln(8)

subtitle('Alternative (shorter) proof:')
pdf.ln(1)
body('Since y is one-hot with y_t = 1, only the j = t term in the sum survives:')
pdf.ln(1)
mono('  delta_i = sum_j [A_dot]_{i,j} * (-y_j/a_j)')
mono('         = [A_dot]_{i,t} * (-1/a_t)')
mono('         = a_t*(delta_{it} - a_i) * (-1/a_t)')
mono('         = -(delta_{it} - a_i)')
mono('         = a_i - delta_{it}')
pdf.ln(1)
body('Case i = t:  delta_t = a_t - 1 = a_t - y_t')
body('Case i != t: delta_i = a_i - 0 = a_i - y_i')
pdf.ln(1)
body('In both cases, delta_i = a_i - y_i, giving delta = a - y.  QED.')

pdf.output('/Users/moka/Documents/EE541/HW6/q2/q2.pdf')
print("q2.pdf generated successfully")
