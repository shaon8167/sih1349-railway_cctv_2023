import face_recognition

# Load a sample picture and learn how to recognize it.
image_path = "pic1.jpg" 
image = face_recognition.load_image_file(image_path)
face_locations = face_recognition.face_locations(image)

print(f"There are {len(face_locations)} face(s) in this image.")

for face_location in face_locations:
    top, right, bottom, left = face_location
    print(f"A face is located at pixel Top: {top}, Left: {left}, Bottom: {bottom}, Right: {right}")