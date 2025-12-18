import cv2
import numpy as np
import os
# 12 bits packing: ######## ######## ########
#                  | 8bits| | 4 | 4  |  8   |
#                  |  lsb | |msb|lsb |  msb |
#                  <-----------><----------->
#                     12 bits       12 bits
# each 3 bytes applies 2 pixels
 
 
def search_files(path, filetype):
    # path：待查找文件的路径
    # filetype：待查找文件的后缀
    
    filelist = []
    file_name_list = []
    for root, subDirs, files in os.walk(path):
        for fileName in files:
            if fileName.endswith(filetype):
                filelist.append(os.path.join(root, fileName))
                file_name_list.append(fileName)
                filelist.sort()
                file_name_list.sort()
    # print(filelist)
    # print(file_name_list)
    return filelist,file_name_list

def trans_raw_to_png_16bit(file_path, file_name_path, save_path, save_num, width, height):
    
    with open("%s"%file_path, "rb") as rawimg:
        # Read the packed 12bits as bytes - each 3 bytes applies 2 pixels
        data = np.fromfile(rawimg, np.uint8, width * height * 3//2)
        
        # Cast the data to uint16 type.
        data = data.astype(np.uint16)  
        ## data shape is (width * height * 3//2, )
        
        # Initialize matrix for storing the pixels.
        result = np.zeros(data.size*2//3, np.uint16)  
        ## result shape is (width * height, )

        # 12 bits packing: ######## ######## ########
        #                  | 8bits| | 4 | 4  |  8   |
        #                  |  lsb | |msb|lsb |  msb |
        #                  <-----------><----------->
        #                     12 bits       12 bits

        # take data from 'data' to 'result' infer to '12 bits packing' above
        result[0::2] = ((data[1::3] & 15) << 8) | data[0::3]
        result[1::2] = (data[1::3] >> 4) | (data[2::3] << 4)
        bayer_im = np.reshape(result, (height, width))

        # cv2.imwrite('./real_data/grey.png', (bayer_im*16).astype(np.uint16))
        # print('save')
        # Apply Demosacing (COLOR_BAYER_BG2BGR gives the best result out of the 4 combinations).
        # The result is BGR format with 16 bits per pixel and 12 bits range [0, 2^12-1].
        # print(np.shape(bayer_im))
        bgr = cv2.cvtColor(bayer_im, cv2.COLOR_BAYER_BG2BGR)  
        # print(bgr.dtype)

        # Show image for testing (multiply by 16 because imshow requires full uint16 range [0, 2^16-1]).
        ##cv2.imshow('bgr', cv2.resize(bgr*16, [width//10, height//10]))
        ##cv2.waitKey()
        ##cv2.destroyAllWindows()
        bgr = bgr.astype(np.uint16)
        # bgr[:,:,0] = bgr[:,:,0] / 1.5
        # bgr[:,:,2] = bgr[:,:,2] * 1.15
        # Convert to uint8 before saving as JPEG (not part of the conversion).
        ##colimg = np.round(bgr.astype(float) * (255/4095))
        ##cv2.imwrite("image_from_BayerRG12p_8bit.jpeg", colimg)

        # Convert to uint16 before saving as png.
        colimg = (bgr*16).astype(np.uint16)

        save = save_path + str('{:03d}'.format(save_num)) + '-' + file_name_path[:-4]+'.png'
        save = save_path + file_name_path[:-4]+'.png'
        
        cv2.imwrite(save, colimg)
        print(save + ' saved!')
        # print('saved!')

    #image_data = cv2.imread('image_from_BayerRG12p_16bit.png')

    #print(np.shape(image_data))
    #print(image_data.max())


test_size = 2048
width = test_size
height = test_size

file_list, file_name_list = search_files('./raw/', '.raw')
save_path = './real_data/'

# print(file_list)
# print(file_name_list)
save_num = 0
for open_path in file_list:
     trans_raw_to_png_16bit(file_path = open_path, file_name_path=file_name_list[save_num], save_path = save_path, save_num = (save_num + 1), width = test_size, height = test_size)
     save_num = save_num + 1


