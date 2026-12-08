"""HDF5 reader for Athena++ ``.athdf`` snapshots.

The public entry point is :func:`readhdf5`, which returns a dictionary of
grid coordinates, cell-centred primitive variables, and derived quantities.
The additional readers handle level-restricted and box-restricted output used
by the export scripts in this repository.
"""

import numpy as np
import h5py

#: Print diagnostic information from the readers.  The command-line drivers set
#: this when ``--verbose`` is given; by default the readers are silent.
VERBOSE = False


def _log(*args, **kwargs):
    """Print only when :data:`VERBOSE` is set."""
    if VERBOSE:
        print(*args, **kwargs)



def readhdf5(filename,varlist=None,num_prim=5,b2s=True):
  with h5py.File(filename,'r') as f:
    if varlist is not None:
      quantities = []# varlist
      data_indices = []
      for varx in varlist:
        #data_indices.append(f.attrs['VariableNames'][:].index(varx))
        #_log(varx)
        quantities.append(varx.encode('UTF-8'))
        data_indices.append(np.where(f.attrs['VariableNames'][:]==varx.encode('UTF-8'))[0][0])
      #_log('quantity_indices',data_indices)
      #_log(varx)
      #_log('VariableNames',f.attrs['VariableNames'][:])
    else:# quantities is None:
      quantities = f.attrs['VariableNames'][:]
      data_indices = np.arange(len(quantities))
    _log('VariableNames',f.attrs['VariableNames'][:]) 
#    quantities = f.attrs[b'VariableNames'][:]
    _log('quantities',quantities)
    #_log(len(quantities))
    if b'rho' in quantities:
      prim=True
      #_log(f[b'prim'])
      data_num=len(quantities)
    else:
      prim=False
      data_num=len(quantities)
    block_size = f.attrs[b'MeshBlockSize']
    root_grid_size = f.attrs[b'RootGridSize']
    #quantity_datasets=['prim','prim','prim','prim','prim','B','B','B']
    #quantity_indices=[0,1,2,3,4,5,6,7,8,9,10,11,12]
    nx1=root_grid_size[0]
    nx2=root_grid_size[1]
    nx3=root_grid_size[2]
    if nx3 > 1:
      dim = 3
    elif nx2 > 1:
      dim = 2
    else:
      dim = 1

    data={}
    # get coord
    for d in range(1,4):
      data['x'+repr(d)+'c']=np.sort(np.unique(f[u'x'+repr(d)+'v'][:].flatten()))
      data['x'+repr(d)+'f']=np.sort(np.unique(f[u'x'+repr(d)+'f'][:].flatten()))
    for q in quantities:
      if b2s:
        data[q.decode('ascii')]=np.zeros((nx3,nx2,nx1))
      else:
        data[q]=np.zeros((nx3,nx2,nx1))

    # Go through blocks in data file
    num_blocks=f.attrs[b'NumMeshBlocks']
    logical_locations = f[b'LogicalLocations'][:]
    for block_num in range(num_blocks):
      #_log(block_num)
      s=1
      block_location = logical_locations[block_num]
      # Calculate fine-level begin indices
      il = block_location[0] * block_size[0] * s
      jl = block_location[1] * block_size[1] * s if dim >= 2 else 0
      kl = block_location[2] * block_size[2] * s if dim == 3 else 0
      # Calculate fine-level end indices
      iu = il + block_size[0] * s
      ju = jl + block_size[1] * s if dim >= 2 else 1
      ku = kl + block_size[2] * s if dim == 3 else 1
      io_vals = range(s)
      jo_vals = range(s) if dim >= 2 else (0,)
      ko_vals = range(s) if dim == 3 else (0,)
      #_log(il,jl,kl)
     #for q,dataset,index in zip(quantities,quantity_datasets,quantity_indices):
      #index_q=0
      for index in data_indices: #range(data_num):
        index_q=np.where(data_indices==index)[0][0]
        if b2s:
          q=quantities[index_q].decode('ascii')
        else:
          q=quantities[index_q]
        for ko in ko_vals:
          for jo in jo_vals:
            for io in io_vals:
              if(prim and index<num_prim):
#  data[q][kl:ku,jl:ju,il:iu]
                data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] = f[b'prim'][index,block_num,:]
#          _log(q,dataset,index)
              elif(prim):
                data[q][kl:ku,jl:ju,il:iu] = f[b'B'][index-num_prim,block_num,:]
              else:
                data[q][kl:ku,jl:ju,il:iu] = f[b'hydro'][index,block_num,:]
        #index_q+=1

  return data

def readhdf5gh(filename):
  NG=2
  with h5py.File(filename,'r') as f:
    quantities = f.attrs['VariableNames'][:]
    _log(quantities)
    _log(len(quantities))
    if 'rho' in quantities:
      prim=True
      data_num=len(quantities)
    else:
      prim=False
      data_num=len(quantities)
    block_size = f.attrs['MeshBlockSize']
    root_grid_size = f.attrs['RootGridSize']
    quantity_datasets=['prim','prim','prim','prim','prim','B','B','B']
    quantity_indices=[0,1,2,3,4,5,6,7]
    nx1=root_grid_size[0]
    nx2=root_grid_size[1]
    nx3=root_grid_size[2]
    if nx3 > 1:
      dim = 3
    elif nx2 > 1:
      dim = 2
    else:
      dim = 1
    _log(nx3,nx2,nx1)
    data={}
    # get coord
    for d in range(1,4):
      data['x'+repr(d)+'c']=np.sort(np.unique(f[u'x'+repr(d)+'v'][:].flatten()))
      data['x'+repr(d)+'f']=np.sort(np.unique(f[u'x'+repr(d)+'f'][:].flatten()))
    for q in quantities:
      data[q]=np.zeros((nx3,nx2+NG*2,nx1+NG*2))

    # Go through blocks in data file
    num_blocks=f.attrs['NumMeshBlocks']
    logical_locations = f['LogicalLocations'][:]
    _log("logical locations X2",max(logical_locations[:,1]))
    for block_num in range(num_blocks):
      #_log(block_num)
      s=1
      block_location = logical_locations[block_num]
      #_log("block_location",block_location)
      # Calculate fine-level begin indices
      il = block_location[0] * (block_size[0]-2*NG) * s+NG
      jl = block_location[1] * (block_size[1]-2*NG) * s+NG if dim >= 2 else 0
      kl = block_location[2] * block_size[2] * s if dim == 3 else 0
      # Calculate fine-level end indices
      iu = il + (block_size[0]-2*NG) * s
      ju = jl + (block_size[1]-2*NG) * s if dim >= 2 else 1
      ku = kl + block_size[2] * s if dim == 3 else 1

      io_vals = range(s)
      jo_vals = range(s) if dim >= 2 else (0,)
      ko_vals = range(s) if dim == 3 else (0,)
      #_log(il,jl,kl)
     #for q,dataset,index in zip(quantities,quantity_datasets,quantity_indices):
      for index in range(data_num):
        q=quantities[index]
        for ko in ko_vals:
          for jo in jo_vals:
            for io in io_vals:
              if(prim and index<5):
#  data[q][kl:ku,jl:ju,il:iu]
                #_log(q,index,np.shape(f['prim'][index,block_num,:])\
                #     ,np.shape(f['prim'][index,block_num,:,NG:-NG,NG:-NG]),\
                #     np.shape(data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s]))
                if(block_location[0]==0):
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io-NG:iu+io:s] = f['prim'][index,block_num,:,NG:-NG,0:-NG]
                elif(block_location[0]==max(logical_locations[:,0])):
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io+NG:s] = f['prim'][index,block_num,:,NG:-NG,NG:]
                elif(block_location[1]==0):
                  data[q][kl+ko:ku+ko:s,jl+jo-NG:ju+jo:s,il+io:iu+io:s] = f['prim'][index,block_num,:,0:-NG,NG:-NG]
                elif(block_location[1]==max(logical_locations[:,1])):
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo+NG:s,il+io:iu+io:s] = f['prim'][index,block_num,:,NG:,NG:-NG]
                else:
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] = f['prim'][index,block_num,:,NG:-NG,NG:-NG]
              elif(prim):
                data[q][kl:ku,jl:ju,il:iu] = f['B'][index-5,block_num,:,NG:-NG,NG:-NG]
              else:
                data[q][kl:ku,jl:ju,il:iu] = f['hydro'][index,block_num,:,NG:-NG,NG:-NG]
 
  return data



def readhdf5ref(filename,level=0,subsample=False,minvar=None):
  with h5py.File(filename,'r') as f:
    varmin=1e40
    _log(f.__dict__)
    _log(f.attrs.keys())
    for key in f.attrs.keys():
      _log(key,f.attrs[key])
    _log(f.keys())
    for key in f.keys():
      _log(key,f[key])
    quantities = f.attrs['VariableNames'][:]
    _log(quantities)
    _log(len(quantities))
    cons=False
    prim=False
    if b'rho' in quantities:
      prim=True
      data_num=len(quantities)
    elif b'dens' in quantities:
      cons=True
      data_num=len(quantities)
    else:
      prim=False
      cons=False
      data_num=len(quantities)
    num_prim=5 #9
    num_cons=5
    block_size = f.attrs['MeshBlockSize']
    root_grid_size = f.attrs['RootGridSize']
    #quantity_datasets=['prim','prim','prim','prim','prim','B','B','B']
    #quantity_indices=[0,1,2,3,4,5,6,7]
    levels = f['Levels'][:]
    _log("list of level",levels)
    nx1=root_grid_size[0]*2**level
    nx2=root_grid_size[1]*2**level if root_grid_size[1] > 1 else 1
    nx3=root_grid_size[2]*2**level if root_grid_size[2] > 1 else 1
   ### find list of data set###
    dataset_names = f.attrs['DatasetNames'][:]
    dataset_sizes = f.attrs['NumVariables'][:]
    dataset_sizes_cumulative = np.cumsum(dataset_sizes)
    variable_names = f.attrs['VariableNames'][:]
    quantity_datasets = []
    quantity_indices = []
    vol_func = lambda rm,rp,thetam,thetap,phim,phip: \
            1.0/3.0*(rp**3-rm**3) * abs(np.cos(thetam)-np.cos(thetap)) * (phip-phim)
      
    for q in quantities:
      var_num = np.where(variable_names == q)[0][0]
      dataset_num = np.where(dataset_sizes_cumulative > var_num)[0][0]
      if dataset_num == 0:
        dataset_index = var_num
      else:
        dataset_index = var_num - dataset_sizes_cumulative[dataset_num-1]
      quantity_datasets.append(dataset_names[dataset_num])
      quantity_indices.append(dataset_index)

    if nx3 > 1:
      dim = 3
    elif nx2 > 1:
      dim = 2
    else:
      dim = 1
    coord = f.attrs['Coordinates'].decode('ascii', 'replace')
    if coord == 'spherical_polar':
      center_func_1 = lambda xm,xp : 3.0/4.0 * (xp**4-xm**4) / (xp**3-xm**3)
      def center_func_2(xm,xp):
        sm = np.sin(xm)
        cm = np.cos(xm)
        sp = np.sin(xp)
        cp = np.cos(xp)
        return (sp-xp*cp - sm+xm*cm) / (cm-cp)
      center_func_3 = lambda xm,xp : 0.5*(xm+xp)


    data=[]
    # get coord
    for d in range(1,4):
# data['x'+repr(d)+'c']=np.sort(np.unique(f[u'x'+repr(d)+'v'][:].flatten()))
# data['x'+repr(d)+'f']=np.sort(np.unique(f[u'x'+repr(d)+'f'][:].flatten()))
    #  nx = (nx1,nx2,nx3)[d-1]
      center_func = (center_func_1,center_func_2,center_func_3)[d-1]
     # xmin = f.attrs['RootGridX'+repr(d)][0]
     # xmax = f.attrs['RootGridX'+repr(d)][1]
      xrat_root = f.attrs['RootGridX'+repr(d)][2]
      #data['x'+repr(d)+'v'] = np.empty(nx)
      #for i in range(nx):
       # data['x'+repr(d)+'v'][i] = \
        #  center_func(data['x'+repr(d)+'f'][i], data['x'+repr(d)+'f'][i+1])

    #for q in quantities:
    #  data[q]=np.zeros((nx3,nx2,nx1))
    #_log('x1c',len(data['x1v']),'x2c',len(data['x2v']),'x3c',len(data['x3v']))
    # Go through blocks in data file
    num_blocks=f.attrs['NumMeshBlocks']
    logical_locations = f['LogicalLocations'][:]
    for block_num in range(num_blocks):
      blk=dict()
    #  _log(block_num)
      block_level = levels[block_num]
      
      block_location = logical_locations[block_num,:]
      for qb,dataset,index in zip(quantities,quantity_datasets,quantity_indices): 
      #for idx in range(len(quantities)):
        q = qb.decode('ascii', 'replace')
        #if prim and idx<num_prim:
        #  blk[q] = f['prim'][idx,block_num,:]
        #elif prim:
        #  blk[q] = f['B'][idx-num_prim,block_num,:]
        #elif cons and idx<num_cons:
        #  blk[q] = f['cons'][idx,block_num,:]
        #elif cons:
        #  blk[q] = f['B'][idx-num_cons,block_num,:]
        #else:
        #  blk[q] = f['hydro'][idx,block_num,:]
        blk[q] = f[dataset][index,block_num,:]
        if minvar is not None:
          if q == minvar and varmin>np.min(blk[q]):
            varmin=np.min(blk[q])
            minblk=block_num
      blk['x1f'] = f['x1f'][block_num,:]
      blk['x2f'] = f['x2f'][block_num,:]
      blk['x3f'] = f['x3f'][block_num,:]
      blk['x1v'] = f['x1v'][block_num,:]
      blk['x2v'] = f['x2v'][block_num,:]
      blk['x3v'] = f['x3v'][block_num,:]
      data.append(blk) 
  #np.save(filename[:-6]+".lvl"+"%01d" % level,data)
    if minvar is not None:
      _log( "minimum ",minvar," is: ",varmin)
      _log("at Block #",minblk, " with level= ",f['Levels'][minblk])
      _log("x1 range:",f['x1f'][minblk,0],f['x1f'][minblk,-1])
      _log("x2 range:",f['x2f'][minblk,0],f['x2f'][minblk,-1])
      _log("x3 range:",f['x3f'][minblk,0],f['x3f'][minblk,-1])
      box=[[f['x1f'][minblk,0],f['x1f'][minblk,-1]],[f['x2f'][minblk,0],f['x2f'][minblk,-1]],[f['x3f'][minblk,0],f['x3f'][minblk,-1]]]
      _log(box)
  return data

def readhdf5refnpy(filename,varlist = None, level=0,subsample=False,save=True,b2s=True):
  with h5py.File(filename,'r') as f:
    if varlist is not None:
      quantities = varlist
    else:# quantities is None:
      quantities = f.attrs['VariableNames'][:]
    #quantities = [str(q) for q in quantities \
    #    if q != 'x1f' and q != 'x2f' and q != 'x3f']
    _log(f.keys)
    _log(f.attrs.keys)
    for k in f.attrs.keys():
        _log(f"{k} => {f.attrs[k]}")
    _log(quantities)
    _log(len(quantities))
    if b'rho' in quantities:
      prim=True
      data_num=len(quantities)
    elif b'dens' in quantities:
      cons=True
      data_num=len(quantities)
    else:
      prim=False
      cons=False
      data_num=len(quantities)
    num_prim=9
    num_cons=5
    ### find list of data set###
    dataset_names = f.attrs['DatasetNames'][:]
    dataset_sizes = f.attrs['NumVariables'][:]
    dataset_sizes_cumulative = np.cumsum(dataset_sizes)
    variable_names = f.attrs['VariableNames'][:]
    quantity_datasets = []
    quantity_indices = []
    vol_func = lambda rm,rp,thetam,thetap,phim,phip: \
            1.0/3.0*(rp**3-rm**3) * abs(np.cos(thetam)-np.cos(thetap)) * (phip-phim)

    for q in quantities:
      var_num = np.where(variable_names == q)[0][0]
      dataset_num = np.where(dataset_sizes_cumulative > var_num)[0][0]
      if dataset_num == 0:
        dataset_index = var_num
      else:
        dataset_index = var_num - dataset_sizes_cumulative[dataset_num-1]
      quantity_datasets.append(dataset_names[dataset_num])
      quantity_indices.append(dataset_index)


    _log('quantity_indices',quantity_indices)
    _log('quantity_datasets',quantity_datasets)

    block_size = f.attrs['MeshBlockSize']
    root_grid_size = f.attrs['RootGridSize']
    #quantity_datasets=['prim','prim','prim','prim','prim','B','B','B']
    #quantity_indices=[0,1,2,3,4,5,6,7]
    levels = f['Levels'][:]
    nx1=root_grid_size[0]*2**level
    nx2=root_grid_size[1]*2**level if root_grid_size[1] > 1 else 1
    nx3=root_grid_size[2]*2**level if root_grid_size[2] > 1 else 1
    lx1 = nx1 // block_size[0]
    lx2 = nx2 // block_size[1]
    lx3 = nx3 // block_size[2]

    if nx3 > 1:
      dim = 3
    elif nx2 > 1:
      dim = 2
    else:
      dim = 1
    max_level = f.attrs['MaxLevel']
    coord = f.attrs['Coordinates']
    if coord == b'spherical_polar':
      center_func_1 = lambda xm,xp : 3.0/4.0 * (xp**4-xm**4) / (xp**3-xm**3)
      def center_func_2(xm,xp):
        sm = np.sin(xm)
        cm = np.cos(xm)
        sp = np.sin(xp)
        cp = np.cos(xp)
        return (sp-xp*cp - sm+xm*cm) / (cm-cp)
      center_func_3 = lambda xm,xp : 0.5*(xm+xp)


    data={}
    # get coord
    for d in range(1,4):
# data['x'+repr(d)+'c']=np.sort(np.unique(f[u'x'+repr(d)+'v'][:].flatten()))
# data['x'+repr(d)+'f']=np.sort(np.unique(f[u'x'+repr(d)+'f'][:].flatten()))
      nx = (nx1,nx2,nx3)[d-1]
      center_func = (center_func_1,center_func_2,center_func_3)[d-1]
      xmin = f.attrs['RootGridX'+repr(d)][0]
      xmax = f.attrs['RootGridX'+repr(d)][1]
      xrat_root = f.attrs['RootGridX'+repr(d)][2]
      if (xrat_root == 1.0):
        data['x'+repr(d)+'f'] = np.linspace(xmin, xmax, nx+1)
      else:
        xrat = xrat_root ** (1.0 / 2**level)
        data['x'+repr(d)+'f'] = \
          xmin + (1.0-xrat**np.arange(nx+1)) / (1.0-xrat**nx) * (xmax-xmin)
      data['x'+repr(d)+'v'] = np.empty(nx)
      for i in range(nx):
        data['x'+repr(d)+'v'][i] = \
          center_func(data['x'+repr(d)+'f'][i], data['x'+repr(d)+'f'][i+1])

    for q in quantities:
      if b2s:
        data[q.decode('ascii')]=np.zeros((nx3,nx2,nx1))
      else:
        data[q]=np.zeros((nx3,nx2,nx1))

    _log('x1c',len(data['x1v']),'x2c',len(data['x2v']),'x3c',len(data['x3v']))
    # Go through blocks in data file
    num_blocks=f.attrs['NumMeshBlocks']
    logical_locations = f['LogicalLocations'][:]
    for block_num in range(num_blocks):
      _log(block_num)
      block_level = levels[block_num]
      block_location = logical_locations[block_num,:]

      if block_level <= level:
        s = 2**(level-block_level)
        # Calculate fine-level begin indices
        il = block_location[0] * block_size[0] * s
        jl = block_location[1] * block_size[1] * s if dim >= 2 else 0
        kl = block_location[2] * block_size[2] * s if dim == 3 else 0
        # Calculate fine-level end indices
        iu = il + block_size[0] * s
        ju = jl + block_size[1] * s if dim >= 2 else 1
        ku = kl + block_size[2] * s if dim == 3 else 1

        io_vals = range(s)
        jo_vals = range(s) if dim >= 2 else (0,)
        ko_vals = range(s) if dim == 3 else (0,)
        _log(il,jl,kl)
       #for q,dataset,index in zip(quantities,quantity_datasets,quantity_indices):
        for index in range(data_num):
          #idxoffset=quantity_indices[0]
          if b2s:
            q=quantities[index].decode('ascii')
          else:
            q=quantities[index]

          for ko in ko_vals:
            for jo in jo_vals:
              for io in io_vals:
                if(False and prim and index<5):
#  data[q][kl:ku,jl:ju,il:iu]
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] = f['prim'][index,block_num,:]
#          _log(q,dataset,index)
                elif(False and prim):
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] = f['B'][index-5,block_num,:]
                else:
                  #for dataset in quantity_datasets:
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] = f[quantity_datasets[index]][quantity_indices[index],block_num,:]
                  #data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] = f['hydro'][index,block_num,:]
      else:
        if subsample:
          # Calculate scale (fine-level stride)
          s = 2**(block_level-level)
          # Calculate coarse-level begin indices
          il = block_location[0] * block_size[0] // s
          jl = block_location[1] * block_size[1] // s if dim >= 2 else 0
          kl = block_location[2] * block_size[2] // s if dim == 3 else 0
          # Calculate coarse-level end indices
          iu = il + block_size[0] // s
          ju = jl + block_size[1] // s if dim >= 2 else 1
          ku = kl + block_size[2] // s if dim == 3 else 1
          # Calculate fine-level offset (nearest cell at or below center) 
          o = int(s/2 - 1) # why not always 0?
          # Assign values
          for index in range(data_num):
            if b2s:
              q=quantities[index].decode('ascii')
            else:
              q=quantities[index]

            #q=quantities[index]
            if(False and prim and index<5):
              data[q][kl:ku,jl:ju,il:iu] = f['prim'][index,block_num,o::s,o::s,o::s]
            elif(False and prim):
              data[q][kl:ku,jl:ju,il:iu] = f['B'][index-5,block_num,o::s,o::s,o::s]
            else:
              #_log(kl,ku,jl,ju,il,iu)
              data[q][kl:ku,jl:ju,il:iu] = f[quantity_datasets[index]][quantity_indices[index],block_num,o::s,o::s,o::s]
#f['hydro'][index,block_num,o::s,o::s,o::s]
        # Apply exact (volume-weighted) restriction
        else:
#    if not subsample and not fast_restrict and max_level > level:
          restricted_data = np.zeros((lx3,lx2,lx1), dtype=bool)

          # Calculate scale
          s = 2**(block_level-level)

          # Calculate fine-level indices
          ir_vals = np.arange(block_size[0])
          jr_vals = np.arange(block_size[1])
          kr_vals = np.arange(block_size[2])

          # Calculate coarse-level indices
          i_vals = ((ir_vals + block_location[0] * block_size[0]) // s)
          j_vals = ((jr_vals + block_location[1] * block_size[1]) // s)
          k_vals = ((kr_vals + block_location[2] * block_size[2]) // s)
          _log(i_vals,j_vals,k_vals)
          # Accumulate values
          for k,kr in zip(k_vals,kr_vals):
            x3m = f['x3f'][block_num,kr]
            x3p = f['x3f'][block_num,kr+1]
            for j,jr in zip(j_vals,jr_vals):
              x2m = f['x2f'][block_num,jr]
              x2p = f['x2f'][block_num,jr+1]
              for i,ir in zip(i_vals,ir_vals):
                x1m = f['x1f'][block_num,ir]
                x1p = f['x1f'][block_num,ir+1]
                vol = vol_func(x1m, x1p, x2m, x2p, x3m, x3p)
                for index in range(data_num):
                  if b2s:
                    q=quantities[index].decode('ascii')
                  else:
                    q=quantities[index]
                  data[q][k,j,i] += f[quantity_datasets[index]][quantity_indices[index],block_num,kr,jr,ir] * vol

              #  for q,dataset,index in \
               #     zip(quantities,quantity_datasets,quantity_indices):
               #   data[q][k,j,i] += f[quantity_datasets[index]][quantity_indices[index],block_num,kr,jr,ir] * vol

          loc1 = block_location[0] // s
          loc2 = block_location[1] // s
          loc3 = block_location[2] // s
          restricted_data[loc3,loc2,loc1] = True
    # Remove volume factors from restricted data
    if not subsample and max_level > level:
      for loc3 in range(lx3):
        for loc2 in range(lx2):
          for loc1 in range(lx1):
            if restricted_data[loc3,loc2,loc1]:
              il = loc1 * block_size[0]
              jl = loc2 * block_size[1]
              kl = loc3 * block_size[2]
              iu = il + block_size[0]
              ju = jl + block_size[1]
              ku = kl + block_size[2]
              for k in range(kl,ku):
                x3m = data['x3f'][k]
                x3p = data['x3f'][k+1]
                for j in range(jl,ju):
                  x2m = data['x2f'][j]
                  x2p = data['x2f'][j+1]
                  for i in range(il,iu):
                    x1m = data['x1f'][i]
                    x1p = data['x1f'][i+1]
                    vol = vol_func(x1m, x1p, x2m, x2p, x3m, x3p)
                    for q in quantities:
                      data[q][k,j,i] /= vol
  if save:
    np.save(filename[:-6]+".lvl"+"%01d" % level,data)
  return data

def readhdf5refbox(filename,box,varlist = None,level=0,subsample=False,blkout=False,save=True,b2s=True,NG1=0,NG2=0,NG3=0,gh_edge=0,debug=False):
  _log('box',box)
  with h5py.File(filename,'r') as f:
    if varlist is not None:
      quantities = varlist
    else:# quantities is None:
      quantities = f.attrs['VariableNames'][:]
    #quantities = [str(q) for q in quantities \
    #    if q != 'x1f' and q != 'x2f' and q != 'x3f']
    if debug:
      print(f.keys)
      print(f.attrs.keys)
      for k in f.attrs.keys():
        print(f"{k} => {f.attrs[k]}")
    _log(quantities)
    _log(len(quantities))
    if b'rho' in quantities:
      prim=True
      data_num=len(quantities)
    elif b'dens' in quantities:
      cons=True
      data_num=len(quantities)
    else:
      prim=False
      cons=False
      data_num=len(quantities)
    num_prim=9
    num_cons=5
    ### find list of data set###
    dataset_names = f.attrs['DatasetNames'][:]
    dataset_sizes = f.attrs['NumVariables'][:]
    dataset_sizes_cumulative = np.cumsum(dataset_sizes)
    variable_names = f.attrs['VariableNames'][:]
    quantity_datasets = []
    quantity_indices = []
    vol_func = lambda rm,rp,thetam,thetap,phim,phip: \
            1.0/3.0*(rp**3-rm**3) * abs(np.cos(thetam)-np.cos(thetap)) * (phip-phim)

    for q in quantities:
      var_num = np.where(variable_names == q)[0][0]
      dataset_num = np.where(dataset_sizes_cumulative > var_num)[0][0]
      if dataset_num == 0:
        dataset_index = var_num
      else:
        dataset_index = var_num - dataset_sizes_cumulative[dataset_num-1]
      quantity_datasets.append(dataset_names[dataset_num])
      quantity_indices.append(dataset_index)
    _log('quantity_indices',quantity_indices)
    _log('quantity_datasets',quantity_datasets)
    block_size = f.attrs['MeshBlockSize']
    root_grid_size = f.attrs['RootGridSize']
    #quantity_datasets=['prim','prim','prim','prim','prim','B','B','B']
    #quantity_indices=[0,1,2,3,4,5,6,7]
    levels = f['Levels'][:]
    nx1=root_grid_size[0]*2**level
    nx2=root_grid_size[1]*2**level if root_grid_size[1] > 1 else 1
    nx3=root_grid_size[2]*2**level if root_grid_size[2] > 1 else 1
    lx1 = nx1 // block_size[0]
    lx2 = nx2 // block_size[1]
    lx3 = nx3 // block_size[2]
    _log('dimension',nx3,nx2,nx1)
    if nx3 > 1:
      dim = 3
    elif nx2 > 1:
      dim = 2
    else:
      dim = 1
    max_level = f.attrs['MaxLevel']
    coord = f.attrs['Coordinates']
    if coord == b'spherical_polar':
      center_func_1 = lambda xm,xp : 3.0/4.0 * (xp**4-xm**4) / (xp**3-xm**3)
      def center_func_2(xm,xp):
        sm = np.sin(xm)
        cm = np.cos(xm)
        sp = np.sin(xp)
        cp = np.cos(xp)
        return (sp-xp*cp - sm+xm*cm) / (cm-cp)
      center_func_3 = lambda xm,xp : 0.5*(xm+xp)
    if coord == b'cartesian':
      center_func_1 = lambda xm,xp : 0.5*(xm+xp)
      center_func_2 = lambda xm,xp : 0.5*(xm+xp)
      center_func_3 = lambda xm,xp : 0.5*(xm+xp)
    data={}
    data={}
    num_blocks=f.attrs['NumMeshBlocks']
    logical_locations = f['LogicalLocations'][:]

    # get coord
    for d in range(1,4):
# data['x'+repr(d)+'c']=np.sort(np.unique(f[u'x'+repr(d)+'v'][:].flatten()))
# data['x'+repr(d)+'f']=np.sort(np.unique(f[u'x'+repr(d)+'f'][:].flatten()))
      nx = (nx1,nx2,nx3)[d-1]
      xmin = f.attrs['RootGridX'+repr(d)][0]
      xmax = f.attrs['RootGridX'+repr(d)][1]
      xrat_root = f.attrs['RootGridX'+repr(d)][2]
      if (xrat_root == 1.0):
        data['x'+repr(d)+'ff'] = np.linspace(xmin, xmax, nx+1)
      else:
        xrat = xrat_root ** (1.0 / 2**level)
        data['x'+repr(d)+'ff'] = \
          xmin + (1.0-xrat**np.arange(nx+1)) / (1.0-xrat**nx) * (xmax-xmin)

    ##modify x?f to fit in the box##
    xminar = [1e20,1e20,1e20]
    xmaxar = [-1e20,-1e20,-1e20]
    offset = [0,0,0]
    blklist=[]
    for block_num in range(num_blocks):
      #_log(block_num)
      block_level = levels[block_num]
      block_location = logical_locations[block_num,:]
      in_count=0
      for d in range(1,4):
        xmin = f['x'+repr(d)+'f'][block_num][0]
        xmax = f['x'+repr(d)+'f'][block_num][-1]
        if (xmin-box[d-1][0])*(xmin-box[d-1][1])<1e-4 \
          and (xmax-box[d-1][0])*(xmax-box[d-1][1])<=1e-4 :
          in_count+=1
          if xmin < xminar[d-1]:
            xminar[d-1]=xmin
          if xmax > xmaxar[d-1]:
            xmaxar[d-1]=xmax
      if in_count==3:
        blklist.append(block_num)
    _log('box range',xminar,xmaxar)
    for d in range(1,4):
      start_index = np.argmin(abs(data['x'+repr(d)+'ff']- xminar[d-1]))
      offset[d-1]=start_index
      end_index = np.argmin(abs(data['x'+repr(d)+'ff'] - xmaxar[d-1]))
      if debug:
        print('start',start_index,'end',end_index)
      data['x'+repr(d)+'f']=data['x'+repr(d)+'ff'][start_index:end_index+1]
      nx = len(data['x'+repr(d)+'f'])-1
      center_func = (center_func_1,center_func_2,center_func_3)[d-1]
      data['x'+repr(d)+'v'] = np.empty(nx)
      for i in range(nx):
        data['x'+repr(d)+'v'][i] = \
          center_func(data['x'+repr(d)+'f'][i], data['x'+repr(d)+'f'][i+1])
    nx1=len(data['x1v'])
    nx2=len(data['x2v'])
    nx3=len(data['x3v'])
    for q in quantities:
      if b2s:
        data[q.decode('ascii')]=np.zeros((nx3,nx2,nx1))
      else:
        data[q]=np.zeros((nx3,nx2,nx1))
    if blkout==True:
      datablk=[]
      for block_num in blklist:
        blk=dict()
        blk['block_level'] = levels[block_num]
        blk['block_location'] = logical_locations[block_num,:]
        for qb,dataset,index in zip(quantities,quantity_datasets,quantity_indices):
          q = qb.decode('ascii', 'replace')
          blk[q] = f[dataset][index,block_num,:]
        blk['x1f'] = f['x1f'][block_num,:]
        blk['x2f'] = f['x2f'][block_num,:]
        blk['x3f'] = f['x3f'][block_num,:]
        blk['x1v'] = f['x1v'][block_num,:]
        blk['x2v'] = f['x2v'][block_num,:]
        blk['x3v'] = f['x3v'][block_num,:]
        datablk.append(blk)
      return datablk

    for block_num in blklist:
      #_log('block_num',block_num)
      block_level = levels[block_num]
      block_location = logical_locations[block_num,:]
      for d in range(1,4):
        xmin = f['x'+repr(d)+'f'][block_num][0]
        xmax = f['x'+repr(d)+'f'][block_num][-1]
     #   _log('x'+repr(d)+'f',xmin,xmax)

      if block_level <= level:
        s = 2**(level-block_level)
        # Calculate fine-level begin indices

        il = block_location[0] * (block_size[0] - 2*NG1) * s + gh_edge*NG1 - offset[0]
        jl = block_location[1] * (block_size[1] - 2*NG2) * s + gh_edge*NG2 - offset[1] if dim >= 2 else 0
        kl = block_location[2] * (block_size[2] - 2*NG3) * s + gh_edge*NG3 -offset[2] if dim == 3 else 0
        if debug:
          print('kl',kl,block_location[2],block_size[2], s ,offset[2])
        # Calculate fine-level end indices
        iu = il + (block_size[0] - 2*NG1) * s
        ju = jl + (block_size[1] - 2*NG2) * s if dim >= 2 else 1
        ku = kl + (block_size[2] - 2*NG3) * s if dim == 3 else 1
        io_vals = range(s)
        jo_vals = range(s) if dim >= 2 else (0,)
        ko_vals = range(s) if dim == 3 else (0,)
    #    _log(il,iu,jl,ju,kl,ku,'s',s)
        #for q,dataset,index in zip(quantities,quantity_datasets,quantity_indices):
        for index in range(data_num):
          #idxoffset=quantity_indices[0]
          if b2s:
            q=quantities[index].decode('ascii')
          else:
            q=quantities[index]

          for ko in ko_vals:
            for jo in jo_vals:
              for io in io_vals:
                #for dataset in quantity_datasets:
                #_log('data shape',np.shape(data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s]),kl,ku,ko,s,q,np.shape(data[q]))
                if NG1==0 and NG2==0 and NG3==0:
                  data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] =\
               f[quantity_datasets[index]][quantity_indices[index],block_num,:]
                elif NG1>0 and NG2>0 and NG3>0:
                  if(False and block_location[0]==0):
                    data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io-NG:iu+io:s] = f['prim'][index,block_num,NG3:-NG3,NG2:-NG2,0:-NG1]
                  elif(False and block_location[0]==max(logical_locations[:,0])):
                    data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io+NG:s] = f['prim'][index,block_num,NG3:-NG3,NG2:-NG2,NG1:]
                  elif(False and block_location[1]==0):
                    data[q][kl+ko:ku+ko:s,jl+jo-NG:ju+jo:s,il+io:iu+io:s] = f['prim'][index,block_num,NG3:-NG3,0:-NG2,NG1:-NG1]
                  elif(False and block_location[1]==max(logical_locations[:,1])):
                    data[q][kl+ko:ku+ko:s,jl+jo:ju+jo+NG:s,il+io:iu+io:s] = f['prim'][index,block_num,NG3:-NG3,NG2:,NG1:-NG1]
                  else:
                    data[q][kl+ko:ku+ko:s,jl+jo:ju+jo:s,il+io:iu+io:s] =\
               f[quantity_datasets[index]][quantity_indices[index],block_num,NG3:-NG3,NG2:-NG2,NG1:-NG1]
             
      else:
        if subsample:
          # Calculate scale (fine-level stride)
          s = 2**(block_level-level)
          # Calculate coarse-level begin indices
          il = block_location[0] * (block_size[0]-2*NG1) // s - offset[0]
          jl = block_location[1] * (block_size[1]-2*NG2) // s - offset[1] if dim >= 2 else 0
          kl = block_location[2] * (block_size[2]-2*NG3) // s - offset[2] if dim == 3 else 0
          # Calculate coarse-level end indices
          iu = il + (block_size[0]-2*NG1) // s
          ju = jl + (block_size[1]-2*NG2) // s if dim >= 2 else 1
          ku = kl + (block_size[2]-2*NG3) // s if dim == 3 else 1
          # Calculate fine-level offset (nearest cell at or below center) 
          o = int(s/2 - 1) # why not always 0?
          #_log(il,iu,jl,ju,kl,ku,'s',s,'o',o)
          # Assign values
          for index in range(data_num):
            if b2s:
              q=quantities[index].decode('ascii')
            else:
              q=quantities[index]

            #q=quantities[index]
            if(False and prim and index<5):
              data[q][kl:ku,jl:ju,il:iu] = f['prim'][index,block_num,o::s,o::s,o::s]
            elif(False and prim):
              data[q][kl:ku,jl:ju,il:iu] = f['B'][index-5,block_num,o::s,o::s,o::s]
            elif NG1==0 and NG2==0 and NG3==0:
              #_log(kl,ku,jl,ju,il,iu)
              if debug:
                print('data shape',np.shape(data[q][kl:ku,jl:ju,il:iu]),s)
              data[q][kl:ku,jl:ju,il:iu] = f[quantity_datasets[index]][quantity_indices[index],block_num,o::s,o::s,o::s]
            elif NG1>0 and NG2>0 and NG3>0:
              data[q][kl:ku,jl:ju,il:iu] = f[quantity_datasets[index]][quantity_indices[index],block_num,o+NG3:-NG3:s,o+NG2:-NG2:s,o+NG1:-NG1:s]
      
        else:
#    if not subsample and not fast_restrict and max_level > level:
          restricted_data = np.zeros((lx3,lx2,lx1), dtype=bool)

          # Calculate scale
          s = 2**(block_level-level)

          # Calculate fine-level indices
          ir_vals = np.arange(block_size[0])
          jr_vals = np.arange(block_size[1])
          kr_vals = np.arange(block_size[2])

          # Calculate coarse-level indices
          i_vals = ((ir_vals + block_location[0] * block_size[0]) // s)
          j_vals = ((jr_vals + block_location[1] * block_size[1]) // s)
          k_vals = ((kr_vals + block_location[2] * block_size[2]) // s)
          #_log(i_vals,j_vals,k_vals)
          # Accumulate values
          for k,kr in zip(k_vals,kr_vals):
            x3m = f['x3f'][block_num,kr]
            x3p = f['x3f'][block_num,kr+1]
            for j,jr in zip(j_vals,jr_vals):
              x2m = f['x2f'][block_num,jr]
              x2p = f['x2f'][block_num,jr+1]
              for i,ir in zip(i_vals,ir_vals):
                x1m = f['x1f'][block_num,ir]
                x1p = f['x1f'][block_num,ir+1]
                vol = vol_func(x1m, x1p, x2m, x2p, x3m, x3p)
                for index in range(data_num):
                  if b2s:
                    q=quantities[index].decode('ascii')
                  else:
                    q=quantities[index]
                  data[q][k,j,i] += f[quantity_datasets[index]][quantity_indices[index],block_num,kr,jr,ir] * vol

              #  for q,dataset,index in \
               #     zip(quantities,quantity_datasets,quantity_indices):
               #   data[q][k,j,i] += f[quantity_datasets[index]][quantity_indices[index],block_num,kr,jr,ir] * vol

          loc1 = block_location[0] // s
          loc2 = block_location[1] // s
          loc3 = block_location[2] // s
          restricted_data[loc3,loc2,loc1] = True
    # Remove volume factors from restricted data
    if not subsample and max_level > level:
      for loc3 in range(lx3):
        for loc2 in range(lx2):
          for loc1 in range(lx1):
            if restricted_data[loc3,loc2,loc1]:
              il = loc1 * block_size[0]
              jl = loc2 * block_size[1]
              kl = loc3 * block_size[2]
              iu = il + block_size[0]
              ju = jl + block_size[1]
              ku = kl + block_size[2]
              for k in range(kl,ku):
                x3m = data['x3f'][k]
                x3p = data['x3f'][k+1]
                for j in range(jl,ju):
                  x2m = data['x2f'][j]
                  x2p = data['x2f'][j+1]
                  for i in range(il,iu):
                    x1m = data['x1f'][i]
                    x1p = data['x1f'][i+1]
                    vol = vol_func(x1m, x1p, x2m, x2p, x3m, x3p)
                    for q in quantities:
                      data[q][k,j,i] /= vol


  if save:
    np.save(filename[:-6]+".lvl"+"%01d" % level,data)
  return data

