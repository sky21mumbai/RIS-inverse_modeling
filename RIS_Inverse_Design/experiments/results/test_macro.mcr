' Auto-Generated CST VBA Script for RIS_Unit_Cell
Sub Main()
   Units.Geometry "mm"
   Units.Frequency "GHz"
   Units.Time "ns"

   ' Define Substrate Material
   With Material
      .Reset
      .Name "Substrate_Er2.65"
      .Folder ""
      .Epsilon "2.65"
      .Mu "1.0"
      .Create
   End With

   ' Define Substrate
   With Brick
      .Reset
      .Name "Substrate"
      .Component "component1"
      .Material "Substrate_Er2.65"
      .Xrange "-4.15", "4.15"
      .Yrange "0.0", "8.0"
      .Zrange "0.0", "1.5"
      .Create
   End With

   ' Define Ground Plane
   With Brick
      .Reset
      .Name "Ground"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-4.15", "4.15"
      .Yrange "0.0", "8.0"
      .Zrange "-0.035", "0.0"
      .Create
   End With

   ' Construct Top Metal Pixel Topology
   With Brick
      .Reset
      .Name "pixel_0_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "0.0000", "1.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_0_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "0.0000", "1.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_0_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "0.0000", "1.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_0_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "0.0000", "1.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_1_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "1.0000", "2.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_1_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "1.0000", "2.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_1_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "1.0000", "2.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_1_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "1.0000", "2.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_2_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "2.0000", "3.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_2_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "2.0000", "3.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_2_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "2.0000", "3.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_2_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "2.0000", "3.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_3_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "3.0000", "4.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_3_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "3.0000", "4.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_3_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "3.0000", "4.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_3_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "3.0000", "4.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_4_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "4.0000", "5.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_4_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "4.0000", "5.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_4_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "4.0000", "5.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_4_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "4.0000", "5.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_5_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "5.0000", "6.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_5_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "5.0000", "6.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_5_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "5.0000", "6.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_5_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "5.0000", "6.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_6_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "6.0000", "7.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_6_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "6.0000", "7.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_6_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "6.0000", "7.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_6_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "6.0000", "7.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_7_0_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-1.1500", "-0.1500"
      .Yrange "7.0000", "8.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_7_0_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "0.1500", "1.1500"
      .Yrange "7.0000", "8.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_7_2_Left"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "-3.1500", "-2.1500"
      .Yrange "7.0000", "8.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With
   With Brick
      .Reset
      .Name "pixel_7_2_Right"
      .Component "component1"
      .Material "Copper (annealed)"
      .Xrange "2.1500", "3.1500"
      .Yrange "7.0000", "8.0000"
      .Zrange "1.5000", "1.5350"
      .Create
   End With

   ' Assign Boundary Conditions
   With Boundary
      .Xmin "unit cell"
      .Xmax "unit cell"
      .Ymin "unit cell"
      .Ymax "unit cell"
      .Zmin "expanded open"
      .Zmax "expanded open"
   End With

   ' Assign Floquet Port
   With FloquetPort
      .Reset
      .Port "1"
      .SetZmax
   End With

   ' Frequency Range
   Solver.FrequencyRange "4.0", "20.0"

   ' Export S11 Touchstone File
   SelectTreeItem("1D Results\S-Parameters\S1,1")
   With ASCIIExport
      .Reset
      .FileName "result.s1p"
      .Execute
   End With

End Sub