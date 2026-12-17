import matplotlib.pyplot as plt
import numpy as np
import matplotlib.offsetbox as ofb
from matplotlib.colors import ListedColormap, BoundaryNorm
from sklearn.metrics.pairwise import pairwise_distances

glasbey_category10_40_rgb = np.array([
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),

    (58, 1, 131),
    (0, 67, 1),
    (15, 255, 169),
    (94, 0, 64),
    (188, 188, 255),
    (216, 175, 162),
    (184, 0, 128),
    (0, 78, 83),
    (107, 101, 0),
    (125, 2, 0),

    (97, 38, 255),
    (255, 255, 154),
    (87, 73, 100),
    (140, 184, 148),
    (148, 252, 255),
    (2, 130, 104),
    (145, 255, 0),
    (131, 0, 160),
    (173, 137, 68),
    (91, 52, 0),

    (255, 192, 243),
    (255, 111, 118),
    (121, 140, 255),
    (221, 0, 255),
    (81, 86, 70),
    (0, 69, 138),
    (255, 191, 96),
    (255, 1, 141),
    (190, 201, 207),
    (175, 152, 181),
])/255

def scatter_plot_axes(ax, data, c=None, s=25, **kwargs):
    if data is None or data.shape[0]==0 or data.shape[1]==0:
        data=np.empty((0, 3))
        c=None
    if ax.name=="3d":
        if data.shape[1]==2:
            data=np.column_stack((data, np.zeros(data.shape[0])))
        elif data.shape[1]==1:
            zeros=np.zeros(data.shape[0])
            data=np.column_stack((data, zeros, zeros))
    else: # 2D (rectilinear)
        if data.shape[1]==1:
            data=np.column_stack((data, np.zeros(data.shape[0])))
            
    if ax.name=="3d":
        out=ax.scatter(data[:, 0], data[:, 1], data[:, 2], c=c, s=s, \
                       **kwargs)
    else:
        out=ax.scatter(data[:, 0], data[:, 1], c=c, s=s, \
                       **kwargs)

    if ax.get_aspect()=="equal":
        ax.set_aspect("equal")
    return out

def scatter_plot(data, c=None, s=25, \
                 figure_kwargs={}, \
                 subplot_kwargs={}, \
                 scatter_kwargs={}):
    fig=plt.figure(**figure_kwargs)

    proj="rectilinear" # 2D
    if data is not None and data.shape[0]>0 and data.shape[1]>2:
        proj="3d"

    ax=fig.add_subplot(111, projection=proj, **subplot_kwargs)

    out=scatter_plot_axes(ax, data, c=c, s=s, \
                          **scatter_kwargs
                          )
        
    return fig, ax, out

def scatter_plot_images_axes(ax, points, images, y, dist, \
                             scatter_kwargs={}, \
                             offset_image_kwargs={}, \
                             annotation_bbox_kwargs={}):
    if not "cmap" in scatter_kwargs:
        scatter_kwargs["cmap"]=ListedColormap(glasbey_category10_40_rgb)

    if not "norm" in scatter_kwargs:
        N=scatter_kwargs["cmap"].N
        scatter_kwargs["norm"]=BoundaryNorm(range(N+1), N)
    
    out=scatter_plot_axes(ax, points, c=y, **scatter_kwargs)

    loc=np.empty((0, points.shape[1]))
    n=len(points)

    if "cmap" not in offset_image_kwargs:
        offset_image_kwargs["cmap"]=plt.cm.gray

    for i in range(n):
        point=points[i, :]
        add=True
        if loc.shape[0]!=0:
            d=pairwise_distances(point.reshape(1, point.shape[0]), loc)
            if np.min(d)<=dist:
                add=False
        if add:
            offsetbox=ofb.OffsetImage(images[i], \
                                      **offset_image_kwargs)
            annotation_bbox=ofb.AnnotationBbox(offsetbox, point, \
                                               **annotation_bbox_kwargs)
            ax.add_artist(annotation_bbox)
            loc=np.row_stack((loc, point))
    return out

def plot_axes(ax, x, Y, formats="o-", labels=None, \
              zorders=None, make_legend=True,\
              plot_kwargs={}, legend_kwargs={}):
    lines=[]
    x=np.array(x)
    Y=np.array(Y)
    for i in range(Y.shape[0]):
        lbl=str(labels[i]) if labels is not None else None
        zord=zorders[i] if zorders is not None else None
        fmt=formats[i] if not isinstance(formats, str) else formats
        mask=np.isfinite(Y[i, :])
        line, =ax.plot(x[mask], Y[i, mask], fmt, label=lbl, \
                       zorder=zord, **plot_kwargs)
        lines.append(line)

    if ax.get_aspect()=="equal":
        ax.set_aspect("equal")
            
    legend=None
    if make_legend:
        legend=ax.legend(handles=lines, **legend_kwargs)

    return lines, legend

def show_images(Img, titles=None, rows=None, cols=None, \
                figure_kwargs={}, \
                subplot_kwargs={}, \
                imshow_kwargs={}
                ):
    figs=[]
    if rows is not None:
        fig=plt.figure(**figure_kwargs)
        figs.append(fig)

    axs=[]
    outs=[]

    if not "cmap" in imshow_kwargs:
        imshow_kwargs["cmap"]=plt.cm.gray

    for i in range(len(Img)):
        if rows is None:
            fig=plt.figure(**figure_kwargs)
            figs.append(fig)

            ax=fig.add_subplot(111, projection="rectilinear", **subplot_kwargs)
        else:
            ax=fig.add_subplot(rows, cols, i+1, projection="rectilinear", **subplot_kwargs)

        if titles is not None:
            ax.set_title(str(titles[i]))

        out=ax.imshow(Img[i], **imshow_kwargs)
        axs.append(ax)
        outs.append(out)

    if len(figs)==1:
        figs=figs[0]
    if len(axs)==1:
        axs=axs[0]
    if len(outs)==1:
        outs=outs[0]

    return figs, axs, outs
