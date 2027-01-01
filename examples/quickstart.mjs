import { XGBClassifier } from 'xgboost-typescript';

const rows = [
  { age: 24, city: 'Hue', visits: 1 },
  { age: 31, city: 'Hanoi', visits: 7 },
  { age: 45, city: 'Hue', visits: 9 },
  { age: 52, city: 'Da Nang', visits: null },
  { age: 38, city: 'Hanoi', visits: 8 },
  { age: 29, city: 'Da Nang', visits: 2 },
];
const answers = ['no', 'yes', 'yes', 'no', 'yes', 'no'];

const model = new XGBClassifier({ nEstimators: 20, maxDepth: 3, minChildWeight: 0 });
model.fit(rows, answers);

const visitor = [{ age: 40, city: 'Hue', visits: 8 }];
console.log(model.predict(visitor)[0]);
