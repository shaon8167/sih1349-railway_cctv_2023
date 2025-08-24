import numpy as np
import cv2 as cv
from motrackers.detectors import YOLOv3
from motrackers import IOUTracker
from motrackers.utils import draw_tracks
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
import time
from collections import defaultdict
import os
import face_recognition
from pose_estimation import get_pose

CONFIDENCE_THRESHOLD = 0.4
NMS_THRESHOLD = 0.4
DRAW_BOUNDING_BOXES = True
USE_GPU = False

VIDEO_FILE = "./VIDEOS/newbag.mp4"
WEIGHTS_PATH = './MODELS/pretrained_models/yolo_weights/yolov3.weights'
CONFIG_FILE_PATH = './MODELS/pretrained_models/yolo_weights/yolov3.cfg'
LABELS_PATH = "./MODELS/pretrained_models/yolo_weights/coco_names.json"

temporalClusterDirection = [] 

model = YOLOv3(
    weights_path=WEIGHTS_PATH,
    configfile_path=CONFIG_FILE_PATH,
    labels_path=LABELS_PATH,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    nms_threshold=NMS_THRESHOLD,
    draw_bboxes=DRAW_BOUNDING_BOXES,
    use_gpu=USE_GPU
)

tracker = IOUTracker(max_lost=30, iou_threshold=0.02, min_detection_confidence=0.4, max_detection_confidence=0.7,tracker_output_format='mot_challenge')

past_location = {0:[0,0]}

### FACE EMBEDDINGS
def get_face_encodings():
    """
    Gets the face encodings for all the known faces in the 'PERSONS' directory.
    """
    # Initialize some variables
    face_encodings = []
    face_names = []
    known_face_encodings = []
    known_face_names = []

    # Path to the 'PERSONS' directory
    persons_dir = "PERSONS"

    # Loop over the folders in the 'PERSONS' directory
    for folder_name in os.listdir(persons_dir):
        folder_path = os.path.join(persons_dir, folder_name)
        
        # Skip any files that might be in the 'PERSONS' directory
        if not os.path.isdir(folder_path):
            continue
        
        # Loop over the images in each 'OFFENDER' directory
        for image_name in os.listdir(folder_path):
            image_path = os.path.join(folder_path, image_name)
            
            # Learn how to recognize the image by encoding it
            current_image = face_recognition.load_image_file(image_path)
            current_face_encoding = face_recognition.face_encodings(current_image)
            
            # Skip images that couldn't be encoded
            if not current_face_encoding:
                print(f"No faces found in the image {image_path}")
                continue
            
            # Add the face encoding to the array of known faces
            known_face_encodings.append(current_face_encoding[0])
            known_face_names.append(folder_name)
            
    return known_face_encodings, known_face_names

def get_direction_vector(past_location, current_location):
    x_diff = current_location[0] - past_location[0]
    y_diff = current_location[1] - past_location[1]

    if y_diff > 0:
        direction = "down"
    elif y_diff < 0:
        direction = "up"
    elif x_diff>0:
        direction= "right"
    elif x_diff<0:
        direction= "left"
    else:
        direction = "none"
    return direction

def get_direction(tracks):
    
    current_location = {}
    current_direction = {}
    for track in tracks:
        if track[1] not in past_location:  
            past_location[track[1]] = [track[2], track[3]]
        else:
            current_location[track[1]] = [track[2], track[3]]
            current_direction[track[1]] = get_direction_vector(past_location[track[1]], current_location[track[1]])
            past_location[track[1]] = current_location[track[1]]


    # if a person is lost, then delete
    all_present_track_ids = [track[1] for track in tracks]
    track_ids_to_delete = [track_id for track_id in past_location if track_id not in all_present_track_ids]
    for track_id in track_ids_to_delete:
        del past_location[track_id]

    return current_direction

#CLUSTER FINDING
def find_clusters_centroids_and_areas(tracks, n_clusters):
    # Extract the center points of bounding boxes from each track
    points = []
    for track in tracks:
        bb_left, bb_top, bb_width, bb_height = track[2], track[3], track[4], track[5]
        center_x = bb_left + bb_width / 2
        center_y = bb_top + bb_height / 2
        points.append([center_x, center_y])

    # Convert list of points to a numpy array
    points = np.array(points)

    # Apply K-means clustering
    try:
        kmeans = KMeans(n_clusters=n_clusters)
        kmeans.fit(points)
        labels = kmeans.labels_
    except:
        labels = np.zeros(len(points))

    # Prepare a dictionary to store results
    clusters_info = {}

    # Compute convex hull, area, and centroid for each cluster
    for i in range(n_clusters):
        cluster_points = points[labels == i]

        if len(cluster_points) < 4:
            continue  # Convex hull requires at least 3 points

        hull = ConvexHull(cluster_points)
        hull_points = cluster_points[hull.vertices]
        centroid = np.mean(hull_points, axis=0)
        area = hull.area

        clusters_info[i] = {'centroid': centroid, 'area': area}

    return clusters_info

#CROWD DENSITY
def monitor_crowd_density(clusters_info, high_density_threshold):

    density_status = {}

    for cluster_id, info in clusters_info.items():
        cluster_area = info['area']
        if cluster_area >= high_density_threshold:
            status = 'High Density'
        else:
            status = 'Normal Density'
        
        density_status[cluster_id] = status

    return density_status

#FLOW DIRECTION
def analyze_flow_direction(directions_in_cluster):
   
    predominant_directions = {}

    for cluster_id, directions in directions_in_cluster.items():
        if directions:
            most_common_direction = max(set(directions), key=directions.count)
            predominant_directions[cluster_id] = most_common_direction
        else:
            predominant_directions[cluster_id] = 'No clear direction'

    return predominant_directions

## GET SPEED AND DIRECTION
def get_speed_and_direction(tracks, past_locations, frame_rate):
    current_locations = {}
    speeds = {}
    directions = {}

    for track in tracks:
        track_id = track[1]
        current_location = np.array([track[6], track[7]])  # x, y coordinates

        if track_id not in past_locations:
            past_locations[track_id] = [current_location]
            speed = 0
        else:
         # Calculate speed
            delta_distance = np.linalg.norm(current_location - past_locations[track_id][-1])
            speed = delta_distance * frame_rate  # pixels per second

        # Store current location
            past_locations[track_id].append(current_location)

        # Get direction
        direction = get_direction_vector(past_locations[track_id][-1], current_location)
        directions[track_id] = direction
        speeds[track_id] = speed

    # Clean up past_locations for tracks that are no longer present
    all_present_track_ids = [track[1] for track in tracks]
    for track_id in list(past_locations.keys()):
        if track_id not in all_present_track_ids:
            del past_locations[track_id]

    return speeds, directions
# STATIONARY TIME
def update_stationary_time(speeds, stationary_times, stationary_threshold=0.5):
    for track_id, speed in speeds.items():
        if speed <= stationary_threshold:
            stationary_times[track_id] += 1
        else:
            stationary_times[track_id] = 0
    return stationary_times

# ABNORMAL BEHAVIOUR
def detect_abnormal_behaviors(stationary_times, abnormal_threshold=50):
    abnormal_behaviors = []
    for track_id, stationary_time in stationary_times.items():
        if stationary_time > abnormal_threshold:
            abnormal_behaviors.append(track_id)
    return abnormal_behaviors

# CALCULATE RISK FACTOR
def calculate_risk_factor(track_id, stationary_times, abnormal_behaviors, max_stationary_time):
    risk_factor = 0

    # Increase risk factor based on stationary time
    stationary_percentage = (stationary_times[track_id] / max_stationary_time) * 100
    risk_factor += min(stationary_percentage, 50)  # Cap at 50%

    # Additional risk for abnormal behavior
    if track_id in abnormal_behaviors:
        risk_factor += 50

    return min(risk_factor, 100)  # Cap total risk at 100%

# DRAW TRACKS
def draw_tracks_2(image, tracks, directions, distances, image_shape, threshold_line_height, stationary_times, abnormal_behaviors, max_stationary_time):
    for track in tracks:
        track_id = track[1]
        bbox = track[2:6]  # Extracting bounding box coordinates
        bbox_color = (0, 0, 255) if track_id in abnormal_behaviors else (0, 255, 0)  # Red for abnormal, green for normal

        # Calculate risk factor
        risk_factor = calculate_risk_factor(track_id, stationary_times, abnormal_behaviors, max_stationary_time)

        # Draw bounding box
        cv.rectangle(image, (int(bbox[0]), int(bbox[1])), (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3])), bbox_color, 2)

        # Display track ID and risk factor
        text = f"ID: {track_id}, Risk: {risk_factor:.2f}%"
        cv.putText(image, text, (int(bbox[0]), int(bbox[1] - 10)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    return image


def get_distance_to_threshold(tracks,threshold_line_height):
    distance = {}
    for track in tracks:
        distance[track[1]] = threshold_line_height - track[3]
    return distance

def detect_abandoned_luggage(bboxes, confidences, class_ids):

    # Class IDs according to COCO dataset
    person_id = 0
    luggage_ids = [24, 26, 28]  # 'backpack' 'handbag' and 'suitcase'

    person_bboxes = [bboxes[i] for i, class_id in enumerate(class_ids) if class_id == person_id]
    luggage_bboxes = [bboxes[i] for i, class_id in enumerate(class_ids) if class_id in luggage_ids]

    abandoned_luggage = []

    for luggage_bbox in luggage_bboxes:
        is_abandoned = True
        for person_bbox in person_bboxes:
            if intersects(luggage_bbox, person_bbox):
                is_abandoned = False
                break
        if is_abandoned:
            abandoned_luggage.append(luggage_bbox)

    return abandoned_luggage

def intersects(bbox1, bbox2):
   
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    if (x1 < x2 + w2 and x1 + w1 > x2 and y1 < y2 + h2 and y1 + h1 > y2):
        return True
    return False

def main(video_path, model, tracker):

    ## get all face encodings
    known_face_encodings, known_face_names = get_face_encodings()
    print(known_face_names)

    cap = cv.VideoCapture(1)
    frame_count = 0
    fps = 0
    start_time = time.time()
    past_locations = {}
    stationary_times = defaultdict(int)
    while True:
        ok, image = cap.read()

        ## rgb image
        rgb_frame = cv.cvtColor(image, cv.COLOR_BGR2RGB)

        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
        face_names = []
        for face_encoding in face_encodings:
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding,tolerance=0.5)
            name = "Unknown"
            
            # Use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = min(range(len(face_distances)), key=face_distances.__getitem__)
            
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
            
            face_names.append(name)
        
        # Display the results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Draw a box around the face
            cv.rectangle(image, (left, top), (right, bottom), (0, 0, 255), 2)
            
            # Draw a label with a name below the face
            cv.rectangle(image, (left, bottom - 35), (right, bottom), (0, 0, 255), cv.FILLED)
            font = cv.FONT_HERSHEY_DUPLEX
            cv.putText(image, name, (left + 6, bottom - 6), font, 0.5, (255, 255, 255), 1)
    

        if not ok:
            print("Cannot read the video feed.")
            break
        
        frame_count += 1

        try:
            if time.time() - start_time >= 1:
                fps = frame_count / (time.time() - start_time)
                # print("FPS:", fps)
                frame_count = 0
                start_time = time.time()
        except:
            pass
        image = cv.resize(image, (1080, 700))

        # draw a yellow line on the image at 75% height of the image
        threshold_line_height = int(image.shape[0] * 0.70)
        cv.line(image, (0, threshold_line_height ), (image.shape[1], threshold_line_height ), (0, 255, 255), 2)

        bboxes, confidences, class_ids = model.detect(image)

        ## GET ABANDONED LUGGAGE BBOXES
        abandoned_luggage_bboxes = detect_abandoned_luggage(bboxes, confidences, class_ids)
        for bbox in abandoned_luggage_bboxes:
            x, y, w, h = bbox
            cv.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)
            ## text to display
            text = "Abandoned Luggage"
            cv.putText(image, text, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


        # keeping only for the persons
        bboxes = bboxes[class_ids == 0]
        confidences = confidences[class_ids == 0]
        class_ids = class_ids[class_ids == 0]
        
        tracks = tracker.update(bboxes, confidences, class_ids)
        directions = get_direction(tracks) # returns a dictionary of directions
        distances = get_distance_to_threshold(tracks,threshold_line_height) # returns a distance

        n_clusters = 3  # Example number of clusters
        clusters_info = find_clusters_centroids_and_areas(tracks, n_clusters)

        # Calculate and display FPS every second
        speeds, directions = get_speed_and_direction(tracks, past_locations, fps)
        stationary_times = update_stationary_time(speeds, stationary_times)
        abnormal_behaviors = detect_abnormal_behaviors(stationary_times)

        ## if area below 500, there is a cluster of people
        clusteredPeople = False
        for cluster_id, info in clusters_info.items():
            if info['area'] < 1000:
                clusteredPeople = True
                ## draw a circle at the centroid with dynamic radius proportionate to the area
                radius = int(np.sqrt(info['area']) / 2)*10
                cv.circle(image, tuple(info['centroid'].astype(int)), radius, (0, 255, 0), 2)

        ## Find all directions of all ids in each ckuster
        directions_in_cluster = {}
        for cluster_id, info in clusters_info.items():
            directions_in_cluster[cluster_id] = []
            for track_id in directions:
                directions_in_cluster[cluster_id].append(directions[track_id])
        
        ## count the maximum occuring direction in each cluster
        max_directions_in_cluster = {}
        for cluster_id, info in clusters_info.items():
            max_directions_in_cluster[cluster_id] = max(set(directions_in_cluster[cluster_id]), key = directions_in_cluster[cluster_id].count)

        ## save in temporalClusterDirection
        if frame_count%30 == 0:
            temporalClusterDirection.append(max_directions_in_cluster)
        ## keep only last 10 frames
        if len(temporalClusterDirection) > 10:
            temporalClusterDirection.pop(0)
        
        ## if the direction of a cluster is same for 10 frames, then the cluster is stable
        stableCluster = False
        for cluster_id, info in clusters_info.items():
            count_up = 0
            count_down = 0
            count_left = 0
            count_right = 0
            count_none = 0
            try:
                for direction in temporalClusterDirection:
                    if direction[cluster_id] == 'up':
                        count_up += 1
                    elif direction[cluster_id] == 'down':
                        count_down += 1
                    elif direction[cluster_id] == 'left':
                        count_left += 1
                    elif direction[cluster_id] == 'right':
                        count_right += 1
                    else:
                        count_none += 1
            except:
                pass

            ## if the direction is same for 10 frames, then the cluster is stable
            if count_none>5:
                stableCluster = True
                print(f"Cluster {cluster_id} is stable")
                ## draw a circle at the centroid with dynamic radius proportionate to the area
                radius = int(np.sqrt(info['area']) / 2)*10
                cv.circle(image, tuple(info['centroid'].astype(int)), radius, (0, 0, 255), 2)
                ## draw the direction of the cluster
                if max_directions_in_cluster[cluster_id] == 'up':
                    cv.arrowedLine(image, tuple(info['centroid'].astype(int)), (int(info['centroid'][0]), int(info['centroid'][1]-radius)), (0, 0, 255), 2)
                elif max_directions_in_cluster[cluster_id] == 'down':
                    cv.arrowedLine(image, tuple(info['centroid'].astype(int)), (int(info['centroid'][0]), int(info['centroid'][1]+radius)), (0, 0, 255), 2)
                elif max_directions_in_cluster[cluster_id] == 'left':
                    cv.arrowedLine(image, tuple(info['centroid'].astype(int)), (int(info['centroid'][0]-radius), int(info['centroid'][1])), (0, 0, 255), 2)
                elif max_directions_in_cluster[cluster_id] == 'right':
                    cv.arrowedLine(image, tuple(info['centroid'].astype(int)), (int(info['centroid'][0]+radius), int(info['centroid'][1])), (0, 0, 255), 2)
                else:
                    pass

        ## CROWD DENSITY
        high_density_threshold = 500
        density_status = monitor_crowd_density(clusters_info, high_density_threshold)
        print(density_status)

        ## FLOW DIRECTIONS
        predominant_directions = analyze_flow_direction(directions_in_cluster)
        print(predominant_directions)
        
        #BELOW THRESHOLD, if 5 people below threshold, then alarm is set
        num_people_below_threshold=0
        for track in tracks:
            if track[3]>threshold_line_height:
                num_people_below_threshold +=1
                if num_people_below_threshold>4:
                    cv.putText(image, "ALERT", (20,50), cv.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 5)
                    
                    print("ALERT")
                    
        ## Intruder detection
        # if a person distance is less than 0, then he/she is an intruder
        intruder_detected = False
        for track_id in distances:
            if distances[track_id] < 0 and num_people_below_threshold>4:
                intruder_detected = True
                print("Intruders detected! , Person ID {}".format(track_id))
                if intruder_detected:
                    print("Inform the security team!!")
            

  

        updated_image = model.draw_bboxes(image.copy(), bboxes, confidences, class_ids)
        updated_image = draw_tracks_2(updated_image, tracks, directions, distances, updated_image.shape, threshold_line_height, stationary_times, abnormal_behaviors, max_stationary_time=30)

       

        cv.imshow("image", updated_image)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()

if __name__ == '__main__':
    main(VIDEO_FILE, model, tracker)
    print("Done.")
    exit(0)