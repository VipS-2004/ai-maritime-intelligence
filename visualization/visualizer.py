import numpy as np
import cv2
import matplotlib.pyplot as plt



def generate_heatmap(results, orig_img):
    """Overlay a Gaussian density heatmap on the original image."""

    h, w, _ = orig_img.shape

    heatmap = np.zeros((h, w), dtype=np.float32)

    for box in results[0].boxes.xyxy:

        x1, y1, x2, y2 = map(int, box.cpu().numpy())

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        cv2.circle(heatmap, (cx, cy), 50, 1, -1)    # cv2.circle(image, center, radius, color, thickness = Fill the entire circle)

    heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)  # What is 0? :- It tells OpenCV to calculate sigmaX automatically based on the kernel size.  OpenCV automatically calculates the Gaussian standard deviation. 
                                                      # Gaussian Standard Deviation (σ) controls how much a Gaussian Blur spreads or smooths information around a pixel.

    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap_color = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    #  cv2.COLORMAP_JET specifies the color mapping.
    #  cv2.applyColorMap() applies that mapping.

    # .astype(np.uint8) :- Converts the floating-point values into unsigned 8-bit integers.     127.5 → 127
                                                                                             #  255.0 → 255

    overlay = cv2.addWeighted(   # It is an OpenCV function that blends two images using specified weight . our sateliitle image and the heatmap 
        orig_img,
        0.6,
        heatmap_color,
        0.4,
        0                      # Additional brightness offset
    )

    

    return overlay


def zone_based_analysis(results, orig_img, grid_size=4):
    """
    Divide image into a grid and count ships per zone.

    Highlights zones by density and identifies hotspots.

    Returns:
        zone_counts array
        hotspot coordinates
    """

    h, w, _ = orig_img.shape

    zone_h = h // grid_size   # Height = 200 pixels
    zone_w = w // grid_size   # Width = 300 pixels

    zone_counts = np.zeros(   # this creates a 4 × 4 NumPy array filled with zeros
        (grid_size, grid_size),
        dtype=int
    )

    # Assign each ship to a grid zone
    for box in results[0].boxes.xyxy:

        x1, y1, x2, y2 = map(
            int,
            box.cpu().numpy()
        )

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        grid_x = min(      # Find the horizontal grid index
            cx // zone_w,  # 1200 // 300 = 4 so gridsize = 4 , 4 - 1 = 3 
            grid_size - 1
        )

        grid_y = min(    # Find the vertical grid index
            cy // zone_h,
            grid_size - 1
        )

        zone_counts[grid_y][grid_x] += 1

    # Draw zone overlay
    overlay = orig_img.copy()

    for i in range(grid_size):

        for j in range(grid_size):    


            # These coordinates represent the grid zone boundaries
            x1 = j * zone_w
            y1 = i * zone_h

            x2 = x1 + zone_w
            y2 = y1 + zone_h

            count = zone_counts[i][j]

            # Green → Yellow → Red
            if count == 0:
                color = (0, 255, 0)

            elif count < 3:
                color = (0, 255, 255)

            else:
                color = (0, 0, 255)

            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                color,
                2        #  thickness of boundary
            )

            cv2.putText(
                overlay,
                str(count),
                (x1 + 10, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

   

    # Find hotspot zones
    max_count = np.max(zone_counts)

    hotspots = (
        np.argwhere(zone_counts == max_count)
        if max_count > 0
        else []
    )

    return zone_counts, hotspots, overlay  


def show_detection_results(results):
    """
    Display YOLOv8 detection results.
    """

    img = results[0].plot()

    plt.figure(figsize=(10, 7))

    plt.imshow(
        cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.axis("off")

    plt.title("YOLOv8 Ship Detection")

    plt.tight_layout()

    plt.show()

    return img
