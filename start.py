import time
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import skimage
import csv
import math
import io
import colour

from zipfile import ZipFile
from urllib.request import urlretrieve
from PIL import Image, ExifTags, ImageCms
from pillow_heif import register_heif_opener

register_heif_opener()




def manual_auto_img_names():
  x = -999
  names = []
  while x != 0 and x != 1:
    try:
      print("Enter 0 to manually select an image to analyze.")
      print("Enter 1 to automatically cycle through all images uploaded.")
      x = int(input())
    except:
      print("Please enter an integer.")

  if x == 0:
    print("Manual mode selected.")
    print("Enter the image file name you want to analyze:")
    names.append(input())
  elif x == 1:
    print("Automatic mode selected.")
    #will go thru all files uploaded
    names = filenames
  print(names)
  return names



def find_threshhold(img_gray):
  threshold = "100"

  while threshold != "DONE":
    try:
      threshold = int(threshold)
    except:
      print("Invalid input: threshold set to 100")
      print("Enter an integer, and try again.")
      threshold = 100
    ret, thresh = cv2.threshold(img_gray, threshold, 255, 0)

    #showing the image to console
    temp = cv2.resize(thresh, (345, 500))
    cv2_imshow(temp)
    time.sleep(1)
    cv2.destroyAllWindows()

    print("Adjust the threshold value until the image below clearly shows the outline on the paper.")
    print("Enter a value from 10 to 240.")
    print("Enter DONE when you are satisfied with this image.")
    print()
    print(f"Current threshold: {threshold}")
    threshold = input()

  #finds high contrast points in the image, which will usually be corners and edges
  #need to find best values and modes for this:
  contours, hierarchy = cv2.findContours(thresh, 1, 2)

  return contours, thresh




def find_rectangles(img, contours):
  rectangles = []
  for cnt in contours:
    #uses the edges and points to outline a shape with its corners
    approx = cv2.approxPolyDP(cnt, 0.01*cv2.arcLength(cnt, True), True)
    #if there's only four corners to the shape
    if len(approx) == 4:
        #will get the four corners as points on the image
        rect = cv2.minAreaRect(cnt)
        points = np.intp(cv2.boxPoints(rect))

        #finds the distances between points
        distances = []
        for i in range(3):
          for j in range(i,3):
            distances.append(float(math.dist(points[i], points[j+1])))

        #finds the average width and height of the rectangle
        distances.sort()
        w = (distances[0]+distances[1])/2
        h = (distances[2]+distances[3])/2

        #makes sure the rectangle is large enough
        if w >= 50 and h >= 50:
          #seeing if the ratio is too close to 1, which would mean this is a square
          if w/h <= 0.9 or w/h >= 1.1:
            rectangles.append({
                "points": points,
                "w" : w,
                "h" : h
            })
  #sorts rectangles by largest to smallest
  def widthSort(rect):
    return rect["w"]
  rectangles.sort(key=widthSort, reverse=True)

  print(f"Number of rectangles detected: {len(rectangles)}")

  return rectangles





def order_points(pts):
  #this makes a set of points that's ordered clockwise, starting from the top-left corner
  rect = np.zeros((4, 2), dtype = "float32")

  #this adds the x and y coordinates.
  #the top-left point is closest to 0, bottom-right is farthest from 0
  s = pts.sum(axis = 1)
  rect[0] = pts[np.argmin(s)]
  rect[2] = pts[np.argmax(s)]

  #this subtracts the x from the y coordinates of the points.
  #the top-right point has the smallest difference, bottom-left point has largest
  diff = np.diff(pts, axis = 1)
  rect[1] = pts[np.argmin(diff)]
  rect[3] = pts[np.argmax(diff)]

  return rect



def choose_rectangle(image, rectangles):
  img = image.copy()
  for i in range(len(rectangles)):
    #drawing the rectangles with specific colors
    #largest rectangles are the most red, smaller rectangles are more yellow and white
    if i < 2:
      cv2.drawContours(img, [rectangles[i]["points"]], 0, (0,100*i,255),20)
    else:
      cv2.drawContours(img, [rectangles[i]["points"]], 0, (100*(i-1),255,255),20)

  #display image
  temp = cv2.resize(img, (345, 500))
  cv2_imshow(temp)
  time.sleep(1)
  cv2.destroyAllWindows()

  print("Select the correct rectangle by entering 1, 2, 3, etc.")
  print("1 is the largest, and most red rectangle. 2 is the second largest, etc.")

  rectangle = int(input()) - 1
  rect = order_points(rectangles[rectangle]["points"])


  return rect





def warp_img(img, rect):
  #size of the template
  width = 3150
  height = 4550
  dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]], dtype = "float32")

  #making a warped version of the image that maps the chosen rectangle onto the template size
  M = cv2.getPerspectiveTransform(rect, dst)
  warped = cv2.warpPerspective(img, M, (width, height))

  #display warped image
  temp = cv2.resize(warped, (345, 500))
  cv2_imshow(temp)
  time.sleep(1)
  cv2.destroyAllWindows()

  return warped





def ROIs(img):
  Calibrations = {}
  ROIs = {}

  #manually selects for the regions of interest
  Calibrations["Red"] = img[300:450, 2000:2150].copy()
  Calibrations["Green"] = img[300:450, 2300:2450].copy()
  Calibrations["Blue"] = img[300:450, 2625:2775].copy()

  Calibrations["White"] = img[625:775, 2000:2150].copy()
  Calibrations["Grey"] = img[625:775, 2300:2450].copy()
  Calibrations["Black"] = img[625:775, 2625:2775].copy()


  ROIs["Row1_Col1"] = img[1425:1525, 650:750].copy()
  ROIs["Row1_Col2"] = img[1425:1525, 1550:1650].copy()
  ROIs["Row1_Col3"] = img[1425:1525, 2425:2525].copy()

  ROIs["Row2_Col1"] = img[2225:2325, 650:750].copy()
  ROIs["Row2_Col2"] = img[2225:2325, 1550:1650].copy()
  ROIs["Row2_Col3"] = img[2225:2325, 2425:2525].copy()

  ROIs["Row3_Col1"] = img[3025:3125, 650:750].copy()
  ROIs["Row3_Col2"] = img[3025:3125, 1550:1650].copy()
  ROIs["Row3_Col3"] = img[3025:3125, 2425:2525].copy()

  ROIs["Row4_Col1"] = img[3850:3950, 650:750].copy()
  ROIs["Row4_Col2"] = img[3850:3950, 1550:1650].copy()
  ROIs["Row4_Col3"] = img[3850:3950, 2425:2525].copy()

  return Calibrations, ROIs





def retrieving_metadata(img_data, img_info):
  #getting general metadata, and which function works can be dependent on the image type
  exif = {}
  try:
    exif_items = img._getexif()
    for k, v in exif_items.items():
      if k in ExifTags.TAGS:
        exif[ExifTags.TAGS[k]] = v
    print("_getexif complete")
  except:
    try:
      exif_items = img.getexif()
      for k, v in exif_items.items():
        if k in ExifTags.TAGS:
          exif[ExifTags.TAGS[k]] = v
      print("getexif complete")
    except:
      print("No metadata found")



  if "ColorSpace" not in exif.keys() or exif["ColorSpace"] != 1:
    try:
      #finding colorspace metadata
      icc = img_info.info.get('icc_profile')
      f = io.BytesIO(icc)
      prf = ImageCms.ImageCmsProfile(f)
      colorspace = prf.profile.profile_description
      illuminant = np.array(prf.profile.media_white_point[1][:2])
      print("not sRGB colorspace, icc profile detected")
    except:
      colorspace = "sRGB"
      illuminant = np.array([0.31272, 0.32903])
      print("No colorspace found, sRGB assumed")
  else:
    #if colorspace information found, and is sRGB
    colorspace = "sRGB"
    illuminant = np.array([0.31272, 0.32903])

  #getting rid of unneeded or identifying information
  tags = ["ImageWidth", "ImageLength", "XResolution", "YResolution", "Orientation", "GPSInfo", "ExifVersion", "Make", "Model", "DateTime", "ComponentsConfiguration", "DateTimeOriginal", "DateTimeDigitized", "ImageDescription", "Software", "SceneType", "ColorSpace", "MakerNote", "HostComputer", "SubjectLocation", "LensSpecification", "LensMake", "LensModel"]
  for tag in tags:
    exif.pop(tag, None)

  for item in exif.items():
    img_data[item[0]] = item[1]

  img_data["ColorSpace"] = colorspace
  img_data["Illuminant"] = illuminant
  print("colorspace:", colorspace, "illuminant:", illuminant)





def xyz_analysis(ROI_data, img, color=None):
  colorspace = ROI_data["ColorSpace"]
  illuminant = ROI_data["Illuminant"]

  try:
    img_xyz = colour.RGB_to_XYZ(img/255, colorspace, illuminant)
  except:
    img_xyz = skimage.color.rgb2xyz(img)


  Xlist = []
  Ylist = []
  Zlist = []

  XYZlist = [Xlist, Ylist, Zlist]
  XYZ = "XYZ"

  #recording the XYZ color information for each pixel in the ROI
  for row in img_xyz:
    for pixel in row:
      Xlist.append(pixel[0])
      Ylist.append(pixel[1])
      Zlist.append(pixel[2])

  #if this is a calibration square, will have a specific color attacted to data variable name
  if not color:
    color = ""
  else:
    color += "_"

  for i in range(3):
    ROI_data[color + XYZ[i]+"_mean"] = float(np.nanmean(XYZlist[i]))
    ROI_data[color + XYZ[i]+"_median"] = float(np.nanmedian(XYZlist[i]))
    ROI_data[color + XYZ[i]+"_min"] = float(np.nanmin(XYZlist[i]))
    ROI_data[color + XYZ[i]+"_max"] = float(np.nanmax(XYZlist[i]))
    ROI_data[color + XYZ[i]+"_std"] = float(np.nanstd(XYZlist[i]))
    ROI_data[color + XYZ[i]+"_var"] = float(np.nanvar(XYZlist[i]))

  return img_xyz





def lab_analysis(ROI_data, img_xyz, color=None):
  img_lab = skimage.color.xyz2lab(img_xyz)

  Llist = []
  Alist = []
  Blist = []

  LABlist = [Llist, Alist, Blist]
  LAB = "LAB"

  for row in img_lab:
    for pixel in row:
      Llist.append(pixel[0])
      Alist.append(pixel[1])
      Blist.append(pixel[2])

  if not color:
    color = ""
  else:
    color += "_"

  for i in range(3):
    ROI_data[color + LAB[i]+"_mean"] = float(np.nanmean(LABlist[i]))
    ROI_data[color + LAB[i]+"_median"] = float(np.nanmedian(LABlist[i]))
    ROI_data[color + LAB[i]+"_min"] = float(np.nanmin(LABlist[i]))
    ROI_data[color + LAB[i]+"_max"] = float(np.nanmax(LABlist[i]))
    ROI_data[color + LAB[i]+"_std"] = float(np.nanstd(LABlist[i]))
    ROI_data[color + LAB[i]+"_var"] = float(np.nanvar(LABlist[i]))

  return img_lab




def colordiff(ROI_data, img_lab, color):
  color += "_"

  #finding the differences in color between the ROI and each color calibration square
  lab_color1 = [ROI_data["L_mean"], ROI_data["A_mean"], ROI_data["B_mean"]]
  lab_color2 = [ROI_data[color + "L_mean"], ROI_data[color + "A_mean"], ROI_data[color + "B_mean"]]

  ROI_data[color + "diff_cie76"] = float(skimage.color.deltaE_cie76(lab_color1, lab_color2))
  ROI_data[color + "diff_cie2000"] = float(skimage.color.deltaE_ciede2000(lab_color1, lab_color2))
  ROI_data[color + "diff_cie94"] = float(skimage.color.deltaE_ciede94(lab_color1, lab_color2))
  ROI_data[color + "diff_cmc"] = float(skimage.color.deltaE_cmc(lab_color1, lab_color2))






#gets input from the user for the known concentrations of chips
def concentrations(ROI_keys):
  print("Enter the concentrations for this image, without units, separated by commas (without spaces), in the following order:")
  print("1    2    3")
  print("4    5    6")
  print("7    8    9")
  print("10   11   12")
  print()
  print("Example: 100,80,60,40,20,X,X,X,X,X,X,X")
  print("100  80   60")
  print("40   20   X")
  print("X    X    X")
  print("X    X    X")

  conc_list = input().split(",")
  conc_dict = {}

  for i, ROI in enumerate(ROI_keys):
    conc_dict[ROI] = conc_list[i]

  return conc_dict




def rotation(img):
  height, width = img.shape[:2]
  #makes sure the height is taller than the width
  if width >= height:
    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

  YN = ""
  while YN != "Y" and YN != "y":
    #display image
    temp = cv2.resize(img, (345, 500))
    cv2_imshow(temp)
    time.sleep(1)
    cv2.destroyAllWindows()

    #allowing the user to correct the orientation of the image
    print("Is this orientation correct? (Y/N)")
    YN = input()

    if YN == "N" or YN == "n":
      img = cv2.rotate(img, cv2.ROTATE_180)
      YN = "Y"

  return img





def write_data_to_csv(all_data):
  print("Enter a file name to save data to:")
  csv_data_file = input()
  if csv_data_file[-4:] != ".csv":
    csv_data_file += ".csv"

  print("file name:", csv_data_file)

  print("Saving data, please wait...")
  fieldnames = []
  for i in range(len(all_data)):
    keys = list(all_data[i].keys())
    if i == 0:
      fieldnames = keys
      continue
    for j in range(len(keys)):
      if keys[j] not in fieldnames:
        fieldnames.append(keys[j])

  #writing data to csv (comma separated values) file
  with open(csv_data_file, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_data)

  print("Data saved!")


filenames = []
uploaded_files = files.upload()
for i in uploaded_files.keys():
  filenames.append(i)
print("Files uploaded:", filenames)

names = manual_auto_img_names()

all_data = []
ROI_keys = ["Row1_Col1", "Row1_Col2", "Row1_Col3",
            "Row2_Col1", "Row2_Col2", "Row2_Col3",
            "Row3_Col1", "Row3_Col2", "Row3_Col3",
            "Row4_Col1", "Row4_Col2", "Row4_Col3"]
conc_dict = concentrations(ROI_keys)

for i in range(len(names)):
  print(f"Reading image {i+1}: {names[i]}...")
  img_info = Image.open(names[i])
  img_info.load()

  img_data = {}
  img_data["Concentration"] = conc_dict
  retrieving_metadata(img_data, img_info)

  img = np.array(img_info)
  img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
  img = cv2.medianBlur(img, 11)
  img = rotation(img)
  img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

  print(f"Threshold for: Image {i+1}: {names[i]}")
  contours, thresh = find_threshhold(img_gray)
  rectangles = find_rectangles(img, contours)
  rect = choose_rectangle(img, rectangles)
  warped_img = warp_img(img, rect)

  Calibration_dict, ROI_dict = ROIs(warped_img)

  print(f"Analyzing: Image {i+1}: {names[i]} ...")

  for color in Calibration_dict.keys():
    color_xyz = xyz_analysis(img_data, Calibration_dict[color], color)
    color_lab = lab_analysis(img_data, color_xyz, color)

  for ROI in ROI_dict.keys():
    ROI_data = img_data.copy()
    try:
      ROI_data["Concentration"] = float(conc_dict[ROI])
    except:
      continue

    ROI_xyz = xyz_analysis(ROI_data, ROI_dict[ROI])
    ROI_lab = lab_analysis(ROI_data, ROI_xyz)

    for color in Calibration_dict.keys():
      colordiff(ROI_data, ROI_lab, color)

    all_data.append(ROI_data)

  print(f"Analysis of Image {i+1}: {names[i]} complete!")
  print()
  print()


write_data_to_csv(all_data)
