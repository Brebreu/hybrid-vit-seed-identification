from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

width, height = 4.68, 2.578
fig = plt.figure(figsize=(width,height), facecolor="white", dpi=600)
ax = fig.add_axes((0,0,1,1), xlim=(0,width), ylim=(0,height))
ax.set_axis_off()
regular = font_manager.FontProperties(fname="C:/Windows/Fonts/times.ttf")
bold = font_manager.FontProperties(fname="C:/Windows/Fonts/timesbd.ttf")

centers = (0.77, 2.34, 3.91)
rows = (2.220, 1.599, 0.978, 0.357)
box_width, box_height = 1.38, 0.437
palette = {"input":"#e4f3df", "resnet":"#e7e6f6", "tokens":"#faf0df",
           "encoder":"#f4e2ec", "classifier":"#e7e6f6"}
border, ink = "#515565", "#191b21"

nodes = {
    "input": (0,0,"Input image","224 × 224 × 3","input"),
    "resnet": (1,0,"Pretrained ResNet50","Through layer4","resnet"),
    "map": (2,0,"Feature map","7 × 7 × 2,048","resnet"),
    "project": (2,1,"Flatten and project","49 × 768","tokens"),
    "cls": (0,1,"Class token","1 × 768","resnet"),
    "concat": (1,1,"Concatenate","CLS + 49 spatial tokens","tokens"),
    "positions": (1,2,"Add positional embeddings","50 × 768","tokens"),
    "transformer": (2,2,"Transformer encoder","12 layers, 12 heads","encoder"),
    "head": (2,3,"Classification head","CLS → LayerNorm → Linear","classifier"),
    "scores": (1,3,"Class scores","10 logits","classifier"),
}
text_boxes = []
for column, row, title, detail, kind in nodes.values():
    x, y = centers[column], rows[row]
    rect = FancyBboxPatch((x-box_width/2,y-box_height/2),box_width,box_height,
        boxstyle="round,pad=0,rounding_size=0.061",facecolor=palette[kind],edgecolor=border,linewidth=0.7)
    ax.add_patch(rect)
    heading=ax.text(x,y+0.069,title,ha="center",va="center",fontproperties=bold,fontsize=8.1,color=ink)
    sub=ax.text(x,y-0.084,detail,ha="center",va="center",fontproperties=regular,fontsize=7.8,color=ink)
    text_boxes.append((rect,(heading,sub)))

for source, target in (("input","resnet"), ("resnet","map"), ("map","project"),
                       ("project","concat"), ("cls","concat"), ("concat","positions"),
                       ("positions","transformer"), ("transformer","head"), ("head","scores")):
    sc, sr = nodes[source][:2]
    tc, tr = nodes[target][:2]
    sx, sy = centers[sc], rows[sr]
    tx, ty = centers[tc], rows[tr]
    if sc == tc:
        start = (sx, sy-box_height/2)
        end = (tx, ty+box_height/2)
    else:
        sign = 1 if tc > sc else -1
        start = (sx+sign*box_width/2, sy)
        end = (tx-sign*box_width/2, ty)
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=6.3,linewidth=0.7,
                  color=border,shrinkA=1.0,shrinkB=1.0,zorder=3))

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for rectangle, labels in text_boxes:
    frame = rectangle.get_window_extent(renderer)
    for label in labels:
        label_box = label.get_window_extent(renderer)
        assert frame.contains(label_box.x0-4, label_box.y0-4) and frame.contains(label_box.x1+4,label_box.y1+4), label.get_text()

output = Path("revision/manuscript/Fig_3_Hybrid_ViT_architecture.png")
fig.savefig(output,dpi=600,facecolor="white",metadata={"Title":"Hybrid ViT architecture"})
print(output.resolve())
