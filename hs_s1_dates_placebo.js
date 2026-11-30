// ============================================================
// HS3 - Sentinel-1 image list around each PLACEBO (dry) period (diagnostic)
// Lists EVERY S1 image over OPEN_ALAIN and CTRL_DESERT from 12 days
// before to 17 days after each event: date, orbit, pass, mean VV/VH, pixel count.
// Purpose: see how many days after the rain each "after" image was taken,
// and why E06 / E10 showed no response. Missing values = -9999.
// ============================================================

var WKT = {
  OPEN_ALAIN:  [[55.6800, 24.2800], [55.6830, 24.2800], [55.6830, 24.2770]],
  CTRL_DESERT: [[55.7100, 24.3250], [55.7150, 24.3250], [55.7150, 24.3200]]
};

var EVENTS = [
  {id: 'P01', start: '2019-01-12', end: '2019-01-13'},
  {id: 'P02', start: '2020-12-16', end: '2020-12-17'},
  {id: 'P03', start: '2021-01-30', end: '2021-01-31'},
  {id: 'P04', start: '2021-10-23', end: '2021-10-24'},
  {id: 'P05', start: '2021-11-29', end: '2021-11-30'},
  {id: 'P06', start: '2022-02-01', end: '2022-02-02'},
  {id: 'P07', start: '2022-04-07', end: '2022-04-08'},
  {id: 'P08', start: '2022-10-04', end: '2022-10-05'},
  {id: 'P09', start: '2022-11-10', end: '2022-11-11'},
  {id: 'P10', start: '2023-11-16', end: '2023-11-17'},
  {id: 'P11', start: '2024-01-07', end: '2024-01-08'},
  {id: 'P12', start: '2024-11-18', end: '2024-11-19'},
  {id: 'P13', start: '2025-03-20', end: '2025-03-21'},
  {id: 'P14', start: '2025-11-18', end: '2025-11-19'},
  {id: 'P15', start: '2019-04-29', end: '2019-04-30'},
  {id: 'P16', start: '2020-10-21', end: '2020-10-22'},
  {id: 'P17', start: '2021-04-09', end: '2021-04-10'},
  {id: 'P18', start: '2023-04-24', end: '2023-04-25'},
  {id: 'P19', start: '2023-10-03', end: '2023-10-04'},
  {id: 'P20', start: '2025-01-01', end: '2025-01-02'},
  {id: 'P21', start: '2025-04-29', end: '2025-04-30'},
  {id: 'P22', start: '2025-10-10', end: '2025-10-11'},
  {id: 'P23', start: '2026-02-13', end: '2026-02-14'},
  {id: 'P24', start: '2026-04-27', end: '2026-04-28'}
];

var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));

function g(dict, key) { return ee.Dictionary(dict).get(key, -9999); }

var parts = [];
EVENTS.forEach(function (ev) {
  Object.keys(WKT).forEach(function (name) {
    var geom = ee.Geometry.Polygon([WKT[name]]);
    var col = s1.filterBounds(geom)
      .filterDate(ee.Date(ev.start).advance(-12, 'day'), ee.Date(ev.end).advance(18, 'day'));
    parts.push(col.map(function (img) {
      var r = img.select(['VV', 'VH']).reduceRegion({
        reducer: ee.Reducer.mean().combine(ee.Reducer.count(), '', true),
        geometry: geom, scale: 10, maxPixels: 1e9});
      return ee.Feature(null, {
        event: ev.id, site: name,
        date: img.date().format('YYYY-MM-dd HH:mm'),
        orbit: img.get('relativeOrbitNumber_start'),
        pass: img.get('orbitProperties_pass'),
        platform: img.get('platform_number'),
        VV: g(r, 'VV_mean'), VH: g(r, 'VH_mean'), n_px: g(r, 'VV_count')
      });
    }));
  });
});

Export.table.toDrive({
  collection: ee.FeatureCollection(parts).flatten(),
  description: 'HS3_s1_dates_placebo',
  fileFormat: 'CSV',
  selectors: ['event', 'site', 'date', 'orbit', 'pass', 'platform', 'VV', 'VH', 'n_px']
});
