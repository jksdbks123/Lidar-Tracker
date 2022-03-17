from BfTableGenerator import *
from DDBSCAN import Raster_DBSCAN
from Utils import *
from multiprocessing import Manager
from multiprocessing import Queue
from multiprocessing import Pipe
from multiprocessing import Process
import time
import sys

class MOT():
    def __init__(self,pcap_path,output_file_path,background_update_time,d ,thred_s ,N ,
                 delta_thred ,step, win_size, eps, min_samples, missing_thred,
                 save_pcd = None, save_Azimuth_Laser_info = False,save_TD_Map = False,save_Labeling_map = False, result_type = 'split',
                 if_vis = True):
        """
        pcap_path : pcap file path 
        background_update_time : background update time (sec)
        """
        self.save_pcd = save_pcd
        self.save_Azimuth_Laser_info = save_Azimuth_Laser_info
        self.save_TDMap = save_TD_Map
        self.save_LabelingMap = save_Labeling_map
        self.pcap_path = pcap_path
        self.output_path = output_file_path
        self.traj_path = None
        self.pcd_path = None
        self.Azimuth_Laser_info_path = None
        self.result_type = result_type
        
        
        # background filtering params 
        self.d = d
        self.thred_s = thred_s
        self.N = N
        self.delta_thred = delta_thred
        self.step = step
        self.win_size = win_size
        self.eps = eps 
        self.min_samples = min_samples
        self.missing_thred = missing_thred
        
        ###
        self.background_update_time = background_update_time
        self.thred_map = None 
        
        
        ###
        self.Tracking_pool = {}
        self.Off_tracking_pool = {}
        self.Global_id = 0

        ### Online holder
        self.Td_maps_queue = Queue(18000) # 200 temp frames
        self.parrnt_conn,self.child_cnn = Pipe()
        
        
        self.if_vis = if_vis

        
    def initialization(self):
        print("Initializing ... ")
        self.traj_path = os.path.join(self.output_path ,'OutputTrajs')
        self.Azimuth_Laser_info_path = os.path.join(self.output_path ,'OutputAzimuthLaserInfo')
        self.Labeling_map_path =  os.path.join(self.output_path,'LabelingMaps')
        self.Td_map_path =  os.path.join(self.output_path ,'TDMaps')

        if 'OutputTrajs' not in os.listdir(self.output_path ):
            os.mkdir(self.traj_path)
        if 'OutputAzimuthLaserInfo' not in os.listdir(self.output_path):
            os.mkdir(self.Azimuth_Laser_info_path)
        if 'LabelingMaps' not in os.listdir(self.output_path):
            os.mkdir(self.Labeling_map_path)
        if 'TDMaps' not in os.listdir(self.output_path ):
            os.mkdir(self.Td_map_path)   
        
        frame_gen = TDmapLoader(self.pcap_path).frame_gen() 
        aggregated_maps = []
        start_time = time.time()
        while True:
            if (time.time() - start_time) > self.background_update_time:
                break
            frame = next(frame_gen)
            
            aggregated_maps.append(frame)
        aggregated_maps = np.array(aggregated_maps)
        print("Generating Background Map: ", aggregated_maps.shape)
        
        self.thred_map = gen_bckmap(aggregated_maps , self.d, self.thred_s, self.N , self.delta_thred, self.step)
        self.db = Raster_DBSCAN(window_size=self.win_size,eps = self.eps, 
                                min_samples= self.min_samples,Td_map_szie=self.thred_map.shape)     
        print("Initialization Done")
    
    def update_bckmap(self):

        start_time = time.time()
        aggregated_maps = []
        while True: 
            aggregated_maps.append(self.parrnt_conn.recv())
            if (time.time() - start_time) > self.background_update_time:
                aggregated_maps = np.array(aggregated_maps)
                print("Generating Background Map:", aggregated_maps.shape)
                self.thred_map = gen_bckmap(aggregated_maps , self.d, self.thred_s, self.N , self.delta_thred, self.step)
                start_time = time.time()
                aggregated_maps = []

    def reading_frames(self,Td_maps_queue):
        frame_gen = TDmapLoader(self.pcap_path).frame_gen() 
        while True:
            frame = next(frame_gen)
            Td_maps_queue.put_nowait(frame)
            self.child_cnn.send(frame)
            # self.child_cnn.close()
            # self.aggregated_maps.put_nowait(frame)

    def mot_tracking(self,Td_maps_queue,A = A,P_em = P,H = H,Q = Q,R = R):
        
        if self.if_vis:
            vis = op3.visualization.Visualizer()
            vis.create_window()
        
        missing_thred = self.missing_thred
        Frame_ind = 0

        while True: #Iterate Until a frame with one or more targets are detected 
            Td_map = Td_maps_queue.get()
            Foreground_map = (Td_map < self.thred_map)&(Td_map != 0)
            Labeling_map = self.db.fit_predict(Td_map= Td_map,Foreground_map=Foreground_map)
            Background_map = (Td_map >= self.thred_map)&(Td_map != 0)
            #mea_init : n x 2 x 2 x 1
            mea_init,app_init,unique_label_init,Labeling_map = extract_xy_interval_merging_TR(Labeling_map,Td_map,Background_map)
            

            if self.save_LabelingMap:
                self.save_Labeling_map(Labeling_map,Frame_ind)
            if self.save_TDMap:
                self.save_TD_map(Td_map,Frame_ind)
            Frame_ind += 1
            
            if len(unique_label_init)>0:
                if self.if_vis:
                    source = self.cur_pcd(Td_map,Labeling_map,self.Tracking_pool)
                    vis.add_geometry(source)
                break
        
        # m: n x 2 x 2 x 1 (n objects , 2 repr point, x and y, 1 col )
        n_observed = mea_init.shape[0]
        n_repr = mea_init.shape[1]
        # mea_init.shape[2]
        n_offset_dim = A.shape[0] - mea_init.shape[2]
        state_init = np.concatenate([mea_init,np.zeros((n_observed,n_repr,n_offset_dim,1))],axis = 2)
        # s: n x 2 x 6 x 1
        P_init = np.full((n_observed,2,P_em.shape[0],P_em.shape[1]),P_em)
        # P: n x 2 x 6 x 6 s
                
        for i,label in enumerate(unique_label_init):
            create_new_detection(self.Tracking_pool,self.Global_id,P_init[i],state_init[i],app_init[i],label,mea_init[i],Frame_ind)
            self.Global_id += 1
                        
        state_cur,P_cur = state_init,P_init 
        
        while True:
            """
            Extract Matrix P and State of each tracklet in Current Tracking Pool
            
            """
            time_a = time.time()

            glb_ids,P_cur,state_cur,heading_vecs,app_cur,mea_cur = [],[],[],[],[],[]
            for glb_id in self.Tracking_pool.keys():
                glb_ids.append(glb_id)
                P_cur.append(self.Tracking_pool[glb_id].P)
                state_cur.append(self.Tracking_pool[glb_id].state)
                app_cur.append(self.Tracking_pool[glb_id].apperance)
                mea_cur.append(self.Tracking_pool[glb_id].mea_seq[-1])
                # heading_vec = cal_heading_vec(self.Tracking_pool[glb_id].post_seq)
                # heading_vecs.append(heading_vec) # 2 x 2 x 1

            glb_ids,P_cur,state_cur,heading_vecs,app_cur = np.array(glb_ids),np.array(P_cur),np.array(state_cur),np.array(heading_vecs),np.array(app_cur)
            # P_cur: n x 2 x 4 x 4
            # state_cur: n x 2 x 4 x 1
            # heading_vecs: n x 2 x 2 x 1
            # read next data 
            Td_map = Td_maps_queue.get()
            Foreground_map = (Td_map < self.thred_map)&(Td_map != 0)
            Labeling_map = self.db.fit_predict(Td_map= Td_map,Foreground_map=Foreground_map)
            Background_map = (Td_map >= self.thred_map)&(Td_map != 0)
            mea_next,app_next,unique_label_next,Labeling_map = extract_xy_interval_merging_TR(Labeling_map,Td_map,Background_map)
             # m: n x 2 x 2 x 1 (n objects , 2 repr point, x and y, 1 col )
             # app: n x 1 x 7 x 1
             # first repr point refers to the one with lower azimuth id 
            if len(glb_ids) >0:
                if len(unique_label_next) > 0:
                    state_cur_,P_cur_ = state_predict(A,Q,state_cur,P_cur) # predict next state  
                    # State_affinity = get_affinity_mat_jpd_TR(state_cur,state_cur_,P_cur_,mea_next)
                    
                    State_affinity = get_affinity_dis_box_TR(state_cur,state_cur_,mea_next,app_next,app_cur)
                    associated_ind_glb,associated_ind_label = linear_assignment_modified_dis(State_affinity)
                    
                    """
                    Failed tracking and new detections
                    """
                    # in a but not in b
                    failed_tracked_ind = np.setdiff1d(np.arange(len(glb_ids)),associated_ind_glb) 
                    
                    if len(failed_tracked_ind) > 0:
                        for fid in failed_tracked_ind:
                            process_fails(self.Tracking_pool,self.Off_tracking_pool,
                                        glb_ids[fid],state_cur_[fid],P_cur_[fid],missing_thred)

                    new_detection_ind = np.setdiff1d(np.arange(len(unique_label_next)),associated_ind_label)
                    if len(new_detection_ind) > 0:
                        for n_id in new_detection_ind:
                            n_repr = mea_init.shape[1]
                            n_offset_dim = A.shape[0] - mea_init.shape[2]
                            state_init = np.concatenate([mea_next[n_id],np.zeros((n_repr,n_offset_dim,1))],axis = 1)
                            
                            create_new_detection(self.Tracking_pool,self.Global_id,np.full((2,P_em.shape[0],P_em.shape[1]),P_em),state_init,
                                                app_next[n_id],unique_label_next[n_id],mea_next[n_id],Frame_ind)
                            self.Global_id += 1
                    
                        
                    if len(associated_ind_glb) != 0:
                        state,P = state_update(A,H,state_cur_[associated_ind_glb],P_cur_[associated_ind_glb],R,mea_next[associated_ind_label])
                        glb_ids = glb_ids[associated_ind_glb]
                        mea_next = mea_next[associated_ind_label]
                        app_next = app_next[associated_ind_label]
                        unique_label_next = unique_label_next[associated_ind_label]
                        
                        """
                        Associate detections 
                        """
                        for i,glb_id in enumerate(glb_ids):

                            associate_detections(self.Tracking_pool,glb_id,state[i],app_next[i],P[i],
                                                unique_label_next[i],
                                                mea_next[i])
                else:
                    state_cur_,P_cur_ = state_predict(A,Q,state_cur,P_cur) # predict next state
                    for i,glb_id in enumerate(glb_ids):

                        process_fails(self.Tracking_pool,self.Off_tracking_pool,
                                    glb_id,state_cur_[i],P_cur_[i],missing_thred)
            else:    
                if len(unique_label_next) > 0:
                    for n_id in range(len(mea_next)):
                        
                        n_repr = mea_init.shape[1]
                        n_offset_dim = A.shape[0] - mea_init.shape[2]
                        state_init = np.concatenate([mea_next[n_id],np.zeros((n_repr,n_offset_dim,1))],axis = 1)
                        create_new_detection(self.Tracking_pool,self.Global_id,np.full((2,P_em.shape[0],P_em.shape[1]),P_em),state_init,
                                                app_next[n_id],unique_label_next[n_id],mea_next[n_id],Frame_ind)
                        self.Global_id += 1
            
            # if self.save_pcd != 'nosave':
            #     self.save_cur_pcd(Td_map,Labeling_map,self.Tracking_pool,Frame_ind)
            if self.save_LabelingMap:
                self.save_Labeling_map(Labeling_map,Frame_ind)
            if self.save_TDMap:
                self.save_TD_map(Td_map,Frame_ind)
            Frame_ind += 1 
            time_b = time.time()
            if self.if_vis:
                pcd = self.cur_pcd(Td_map,Labeling_map,self.Tracking_pool)
                source.points = pcd.points
                source.colors = pcd.colors
                vis.update_geometry(source)
                vis.poll_events()
                vis.update_renderer()   
            time_c = time.time()
            sys.stdout.write('\rProcessing Time (ms): {}, Visualization Time (ms): {}'.format(round((time_b - time_a) * 1000,2), round((time_c - time_b) * 1000),2))
            sys.stdout.flush()     
        vis.destroy_window() 

        # """
        # Release all tracking obj into off tracking pool
        # """
        # release_ids = [glb_id for glb_id in self.Tracking_pool.keys()]
        # for r_id in release_ids:
        #     self.Off_tracking_pool[r_id] = self.Tracking_pool.pop(r_id)
                    
    def save_TD_map(self,Td_map,f):
        np.save(os.path.join(self.Td_map_path,'%06.0f.npy'%f),Td_map)
    def save_Labeling_map(self,Labeling_map,f):
        np.save(os.path.join(self.Labeling_map_path,'%06.0f.npy'%f),Labeling_map)

    def save_result(self,ref_LLH,ref_xyz):
        
        if 'OutputTrajs' not in os.listdir(self.data_collector.output_path ):
            self.traj_path = os.path.join(self.data_collector.output_path,'OutputTrajs')
            os.mkdir(self.traj_path)
        
        print('Generating Traj Files...')
        T = generate_T(ref_LLH,ref_xyz)

        if self.result_type == 'split':
            keys = []
            start_frame = []
            lengths = []
            for key in tqdm(self.Off_tracking_pool):  
                sum_file = get_summary_file_split(self.Off_tracking_pool[key].post_seq,self.Off_tracking_pool[key].mea_seq)
                sum_file.to_csv(self.traj_path + '/{}.csv'.format(key),index = False)
                keys.append(key)
                start_frame.append(self.Off_tracking_pool[key].start_frame)
                lengths.append(len(self.Off_tracking_pool[key].post_seq))
                
            pd.DataFrame({
                'Glb_ID':keys,
                'Start_Frame':start_frame,
                'Len':lengths
            }).to_csv(self.data_collector.output_path+'/Summary.csv')
        else:
            sums_0 = []
            sums_1 = []
            keys = []
            start_frame = []
            lengths = []
            for key in tqdm(self.Off_tracking_pool):  

                sum_file_0,sum_file_1 = get_summary_file_TR(self.Off_tracking_pool[key].post_seq,self.Off_tracking_pool[key].mea_seq,
                                            key,self.Off_tracking_pool[key].start_frame,self.Off_tracking_pool[key].app_seq,self.missing_thred,T) 
                sum_file_0 = sum_file_0.iloc[:-self.missing_thred]
                sum_file_1 = sum_file_1.iloc[:-self.missing_thred]
                sums_0.append(sum_file_0)
                sums_1.append(sum_file_1)
                keys.append(key)
                start_frame.append(self.Off_tracking_pool[key].start_frame)   
                lengths.append(len(sum_file_0))    
            sums_0 = pd.concat(sums_0)
            sums_1 = pd.concat(sums_1)
            sums_0 = sums_0.reset_index(drop=True).astype('float32')
            sums_1 = sums_1.reset_index(drop=True).astype('float32')
            df_target_0 = process_traj_data(sums_0)
            df_target_1 = process_traj_data(sums_1)

            classifier = pickle.load(open('./Classifier/Classifier.sav', 'rb'))
            sums_0 = classify_trajs(sums_0,df_target_0,classifier=classifier)
            sums_1 = classify_trajs(sums_1,df_target_1,classifier=classifier)
            sums_0.to_csv(self.traj_path + '/Trajctories_0.csv',index = False)
            sums_1.to_csv(self.traj_path + '/Trajctories_1.csv',index = False)
            pd.DataFrame({
                'Glb_ID':keys,
                'Start_Frame':start_frame,
                'Len':lengths
            }).to_csv(self.data_collector.output_path+'/Summary.csv')

            
    def cur_pcd(self,Td_map,Labeling_map,Tracking_pool):
        td_freq_map = Td_map
        Xs = []
        Ys = []
        Zs = []
        if self.save_Azimuth_Laser_info:
            Azimuth_channels = []
            Laser_ids = []
            Distances = []

        Labels = []
        for i in range(td_freq_map.shape[0]):
            longitudes = theta[i] * np.pi / 180
            latitudes = azimuths * np.pi / 180 
            hypotenuses = td_freq_map[i] * np.cos(longitudes)
            X = hypotenuses * np.sin(latitudes)
            Y = hypotenuses * np.cos(latitudes)
            Z = td_freq_map[i] * np.sin(longitudes)
            if self.save_pcd == 'Filtered':
                Valid_ind = (td_freq_map[i] != 0)&(td_freq_map[i]<self.thred_map[i]) # None zero index
            else:
                Valid_ind = td_freq_map[i] != 0 
            Xs.append(X[Valid_ind])
            Ys.append(Y[Valid_ind])
            Zs.append(Z[Valid_ind])
            Labels.append(Labeling_map[i][Valid_ind])
            if self.save_Azimuth_Laser_info:
                Azimuth_channels.append(np.where(Valid_ind)[0])
                Laser_ids.append(i*np.ones(Valid_ind.sum()).astype('int'))
                Distances.append(td_freq_map[i][Valid_ind])
                
        Xs = np.concatenate(Xs)
        Ys = np.concatenate(Ys)
        Zs = np.concatenate(Zs)
        if self.save_Azimuth_Laser_info :
            Azimuth_channels = np.concatenate(Azimuth_channels)
            Laser_ids = np.concatenate(Laser_ids)
            Distances = np.concatenate(Distances)
            LA_info = np.concatenate([Laser_ids.reshape(-1,1),Azimuth_channels.reshape(-1,1),Distances.reshape(-1,1)],axis = 1)
            
        Labels = np.concatenate(Labels).astype('int')
        Colors = np.full((len(Labels),3),np.array([[153,153,153]])/256)
        for key in Tracking_pool:
            label_cur_frame = Tracking_pool[key].label_seq[-1]
            if label_cur_frame != -1:
                Colors[Labels == label_cur_frame] = color_map[key%len(color_map)]
                    
        pcd = op3.geometry.PointCloud()
        XYZ = np.concatenate([Xs.reshape(-1,1),Ys.reshape(-1,1),Zs.reshape(-1,1)],axis = 1)
        pcd.points = op3.utility.Vector3dVector(XYZ)
        pcd.colors = op3.utility.Vector3dVector(Colors)

        return pcd

    def save_cur_pcd(self,pcd,f):
        op3.io.write_point_cloud(os.path.join(self.pcd_path,'%06.0f.pcd'%f), pcd)

    # def show_vis(self,pcd_queue):
    #     vis = op3.visualization.Visualizer()
    #     vis.create_window()
    #     source = op3.geometry.PointCloud()
    #     vis.add_geometry(source)
    #     while True:
    #         cur_pcd = pcd_queue.get()
    #         source.points = cur_pcd.points
    #         source.colors = cur_pcd.colors
    #         self.vis.update_geometry(source)
    #         self.vis.poll_events()
    #         self.vis.update_renderer()

    def run(self):
        self.initialization()
        p_tracking = Process(target = self.mot_tracking, args = [self.Td_maps_queue,])
        p_reading  = Process(target = self.reading_frames, args = [self.Td_maps_queue,])
        # p_vis = Process(target = self.show_vis, args = [self.pcd_queue])
        p_update = Process(target = self.update_bckmap) 
        p_tracking.start()
        p_reading.start()
        # p_vis.start()
        p_update.start()
        p_tracking.join()
        p_reading.join()
        # p_vis.join()
        p_update.join()

if __name__ == "__main__":
    params = {
        "win_size":[5,13],
        "eps" : 1.5,
        "min_samples" : 12,
        "background_update_time":60,
        "d" : 1.5,
        "thred_s" : 0.4,
        "N": 20,
        "delta_thred" : 1e-3,
        "step" : 0.1,
        "missing_thred" : 8
        }

    pcap_path = r'D:/LiDAR_Data/MidTown/Thoma/2021-12-18-12-0-0.pcap'
    output_file_path = r'D:/LiDAR_Data/MidTown/Thoma'
    
    mot = MOT(pcap_path,output_file_path,**params)
    mot.run()
    # mot.mot_tracking(A,P,H,Q,R)
    # mot.save_result(ref_LLH,ref_xyz)
